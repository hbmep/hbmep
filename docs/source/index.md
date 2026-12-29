---
github_url: https://github.com/hbmep/hbmep/docs
---

# hbMEP

hbMEP is a Python library for hierarchical Bayesian estimation of motor-evoked potential (MEP) size recruitment curves.

[![](https://img.shields.io/badge/DOI-10.1016%2Fj.brs.2025.09.008-blue.svg)](https://doi.org/10.1016/j.brs.2025.09.008)
[![](https://img.shields.io/badge/stats.AP-arXiv:2407.08709-B31B1B.svg)](http://doi.org/10.48550/arXiv.2407.08709)
[![](https://github.com/hbmep/hbmep/actions/workflows/documentation.yaml/badge.svg)](https://github.com/hbmep/hbmep/actions/workflows/documentation.yaml)
[![](https://github.com/hbmep/hbmep/actions/workflows/pages/pages-build-deployment/badge.svg)](https://github.com/hbmep/hbmep/actions/workflows/pages/pages-build-deployment)

## How to use this guide

```{warning}
This guide is a work in progress. If you have any questions or suggestions, please let us know by opening an issue on the [GitHub issue tracker](https://github.com/hbmep/hbmep/issues).
```

To begin, you can follow the {ref}`installation` guide to install hbMEP on your computer.
After that, you can learn most of what you need from the tutorials below.
We recommend starting with {ref}`getting_started` and going from there.

We welcome bug reports, patches, feature requests, and other comments via [the GitHub issue tracker](https://github.com/hbmep/hbmep/issues).

```{toctree}
:caption: User Guide
:maxdepth: 2

user/installation
```

```{toctree}
:caption: Examples
:maxdepth: 1

examples/getting_started
examples/mixture_extension
examples/using_logistic5
```

```{toctree}
:caption: API Reference
:maxdepth: 1

api/base_model
api/standard
api/functional
api/inverse
api/integrate
api/metrics
```
