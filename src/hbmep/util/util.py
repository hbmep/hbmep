import os
import sys
import logging
from time import time, perf_counter
from functools import wraps
from collections.abc import Iterable, Callable

from io import BytesIO
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)
FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def timing(f):
    @wraps(f)
    def wrap(*args, **kw):
        ts = time()
        result = f(*args, **kw)
        te = time()
        time_taken = te - ts
        hours_taken = time_taken // (60 * 60)
        time_taken %= (60 * 60)
        minutes_taken = time_taken // 60
        time_taken %= 60
        seconds_taken = time_taken % 60
        if hours_taken:
            message = \
                f"func:{f.__name__} took: {hours_taken:0.0f} hr and " + \
                f"{minutes_taken:0.0f} min"
        elif minutes_taken:
            message = \
                f"func:{f.__name__} took: {minutes_taken:0.0f} min and " + \
                f"{seconds_taken:0.2f} sec"
        else:
            message = f"func:{f.__name__} took: {seconds_taken:0.2f} sec"
        logger.info(message)
        return result
    return wrap


def enable_logging(output=None, *, level=logging.INFO, format=FORMAT):
    handlers = [
        logging.StreamHandler(stream=sys.__stderr__),
    ]

    output_file = None

    if output is not None:
        root, ext = os.path.splitext(output)
        output_file = os.path.join(output, "logs.log") if not ext else output

        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        handlers = [logging.FileHandler(output_file, mode="w")] + handlers

    logging.basicConfig(
        format=format,
        level=level,
        handlers=handlers,
        force=True
    )

    if output_file is not None:
        logger.info(f"Logging to {output_file}")

    return


def invert_combination(
    combination: tuple[int],
    columns: list[str],
    encoder: dict[str, LabelEncoder],
) -> tuple:
    return tuple(
        encoder[column].inverse_transform(np.array([value]))[0]
        for (column, value) in zip(columns, combination)
    )


def generate_response_colors(n: int, palette="rainbow", low=0, high=1):
    return sns.color_palette(palette=palette, as_cmap=True)(np.linspace(low, high, n))


def make_pdf(figures: list[Figure], output_path: str, dpi=100):
    """
    Save a list of matplotlib figures to a multi-page PDF.

    Args:
        figures (List[Figure]): List of figures to save.
        output_path (str): Path to the output PDF file.
    """
    if Path(output_path).suffix.lower() == ".svg":
        return make_svg(figures, output_path, dpi=dpi)
    logger.info(f"Saving pdf...")
    with PdfPages(output_path) as pdf:
        for fig in figures:
            pdf.savefig(fig, bbox_inches='tight', dpi=dpi)
            plt.close(fig)
    logger.info(f"Saved to {output_path}")
    return


def _record_would_be_handled_elsewhere(
    record: logging.LogRecord,
    this_handler: logging.Handler
) -> bool:
    """
    Walk up the logger hierarchy and see whether any other handler would handle
    this record (based on handler levels + filters).
    """
    logger = logging.getLogger(record.name)
    while logger is not None:
        for h in logger.handlers:
            if h is this_handler:
                continue
            if record.levelno >= h.level and h.filter(record):
                return True

        if not logger.propagate:
            break
        logger = logger.parent

    return False


class _HBMEPFallbackHandler(logging.StreamHandler):
    """
    Emits log records ONLY if they would otherwise be dropped (no handler in the
    logger chain would handle them at this level).

    This lets the library be verbose by default without double-printing when the
    user configures logging.
    """
    def emit(self, record: logging.LogRecord) -> None:
        if os.environ.get("HBMEP_DISABLE_FALLBACK_LOGGING") == "1":
            return

        if _record_would_be_handled_elsewhere(record, self):
            return

        super().emit(record)


def _enable_fallback_logging(*, level=logging.INFO, format=FORMAT, stream=None):
    """
    Install a fallback console handler for the hbmep logger so INFO logs show up
    even if the user never calls logging.basicConfig / enable_logging().
    It auto-disables itself when another handler would handle the record.
    """
    base = logging.getLogger("hbmep")
    if base.level == logging.NOTSET:
        base.setLevel(level)
    if any(isinstance(h, _HBMEPFallbackHandler) for h in base.handlers):
        return
    handler = _HBMEPFallbackHandler(stream or sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(format))
    base.addHandler(handler)


def run_batched(
    fn: Callable,
    tasks: Iterable,
    *,
    batch_size: int = 8,
    n_jobs: int | None = None,
    skip_none: bool = True,
    verbose: bool = True,
):
    """
    Run fn(*task) for tasks in parallel batches.
    """
    tasks = list(tasks)

    if n_jobs is None:
        n_jobs = -1

    out = []

    t0 = perf_counter()

    for start in range(0, len(tasks), batch_size):
        stop = min(start + batch_size, len(tasks))

        if verbose:
            print(f"Processing batch {start} to {stop}...")

        batch = tasks[start:stop]
        batch_t0 = perf_counter()

        if (n_jobs == 1) or (batch_size == 1):
            results = [fn(*task) for task in batch]
        else:
            results = Parallel(n_jobs=n_jobs)(
                delayed(fn)(*task)
                for task in batch
            )

        for r in results:
            if skip_none and r is None:
                continue
            out.append(r)

        batch_dt = perf_counter() - batch_t0

        if verbose:
            total_dt = perf_counter() - t0
            print(
                f"Finished batch {start}:{stop} "
                f"in {batch_dt:.2f}s "
                f"(total {total_dt:.2f}s)"
            )

        del results

    return out


def make_svg(figures, output_path, dpi=100, gap=12):
    """Stack figures vertically in one SVG."""
    pages = []

    for i, fig in enumerate(figures):
        buffer = BytesIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight", dpi=dpi)
        page = ET.fromstring(buffer.getvalue())

        _, _, width, height = map(float, page.attrib["viewBox"].split())

        ids = {
            element.attrib["id"]: f"fig{i}_{element.attrib['id']}"
            for element in page.iter()
            if "id" in element.attrib
        }

        for element in page.iter():
            for key, value in list(element.attrib.items()):
                if key == "id":
                    element.set(key, ids[value])
                elif key in ("href", "{http://www.w3.org/1999/xlink}href"):
                    if value.startswith("#") and value[1:] in ids:
                        element.set(key, "#" + ids[value[1:]])
                else:
                    element.set(
                        key,
                        re.sub(
                            r"url\\(#([^)]+)\\)",
                            lambda match: f"url(#{ids.get(match[1], match[1])})",
                            value,
                        ),
                    )

        pages.append((page, width, height))

    if not pages:
        raise ValueError("No figures to save")

    width = max(w for _, w, _ in pages)
    height = sum(h for _, _, h in pages) + gap * (len(pages) - 1)

    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": f"{width}pt",
            "height": f"{height}pt",
            "viewBox": f"0 0 {width} {height}",
        },
    )

    y = 0
    for page, w, h in pages:
        page.attrib.update(
            x="0", y=str(y), width=str(w), height=str(h)
        )
        root.append(page)
        y += h + gap

    ET.ElementTree(root).write(
        Path(output_path), encoding="utf-8", xml_declaration=True
    )

    for fig in figures:
        plt.close(fig)
