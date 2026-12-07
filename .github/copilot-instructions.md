# Sigima AI Coding Agent Instructions

This document provides essential guidance for AI coding agents working on the Sigima codebase—the computation engine powering DataLab's signal and image processing.

## Project Overview

**Sigima** is a **headless Python library** providing scientific computation functions for 1D signals and 2D images. It is **GUI-independent** (no Qt binding required; it depends on guidata, from PlotPyStack, for its parameter classes) and designed for testability, modularity, and remote execution.

### Core Architecture: Three-Layer Model

Sigima separates concerns into three distinct layers:

1. **`sigima.objects`**: Data model (`SignalObj`, `ImageObj` wrapping NumPy arrays)
2. **`sigima.proc`**: High-level computation functions operating on objects
3. **`sigima.tools`**: Low-level NumPy algorithms (used by `proc` and external projects)

```python
# Example: Processing a signal object (high-level)
import numpy as np

import sigima.params
import sigima.proc.signal as sips
from sigima.objects import create_signal

x = np.linspace(0, 10, 100)
obj = create_signal("My signal", x, np.sin(x))
result = sips.normalize(obj, sigima.params.NormalizeParam.create(method="maximum"))

# Example: Using low-level tools directly (NumPy arrays)
from sigima.tools.signal import peakdetection

peak_indices = peakdetection.peak_indices(obj.y, thres=0.5)
```

**Key Design Principle**: `sigima.tools` fills gaps in NumPy/SciPy/scikit-image, not a general-purpose replacement. DataLab uses many `tools` functions independently of the object model.

### Technology Stack

- **Python**: 3.10+ (`from __future__ import annotations`)
- **Core**: NumPy (≥1.22), SciPy (≥1.10.1), scikit-image (≥0.19.2), pandas (≥1.4)
- **GUI Parameters**: guidata (≥3.17.0) for `DataSet` parameter classes (no Qt binding required)
- **Optional extras**: `opencv` (opencv-python-headless ≥4.10.0.84, for `blob_opencv`), `plotly` (Plotly backend of `sigima.viz`); `pydicom` (in no extra) is required to read DICOM files
- **Testing**: pytest with `--gui` flag for visual validation
- **Linting**: Ruff (preferred), Pylint
- **Docs**: Sphinx with French translations (sphinx-intl)

### Workspace Structure

```
Sigima/
├── sigima/
│   ├── objects/          # Data model (SignalObj, ImageObj, ROI)
│   │   ├── signal/       # SignalObj implementation
│   │   ├── image/        # ImageObj implementation
│   │   └── scalar/       # GeometryResult, TableResult
│   ├── proc/             # High-level computation functions
│   │   ├── base.py       # Common processing (ROI, arithmetic)
│   │   ├── signal/       # Signal processing (filtering, FFT, fitting, etc.)
│   │   ├── image/        # Image processing (edges, morphology, detection)
│   │   └── decorator.py  # @computation_function decorator
│   ├── tools/            # Low-level NumPy algorithms
│   │   ├── signal/       # Signal algorithms (peak detection, stability, etc.)
│   │   └── image/        # Image algorithms (detection, geometry, etc.)
│   ├── io/               # I/O for signals/images (CSV, formats)
│   ├── viz/              # Visualization utilities (PlotPy, Matplotlib and Plotly backends)
│   ├── data/             # Bundled test/example data files
│   ├── params.py         # Centralized parameter import (re-exports from proc/)
│   ├── client/           # SimpleRemoteProxy for DataLab control
│   └── tests/            # pytest test suite
├── scripts/
│   └── run_with_env.py   # Environment loader (.env support)
├── .env                  # PYTHONPATH=.;../guidata;../plotpy
└── pyproject.toml
```

**Related Projects** (sibling directories):
- `../DataLab/` - GUI application using Sigima
- `../PlotPy/` - Plotting library (used in tests with `--gui`)
- `../guidata/` - Parameter/configuration framework

## Development Workflows

### Running Commands

**ALWAYS use `scripts/run_with_env.py`** to load `.env` before running Python commands:

```powershell
# ✅ CORRECT
python scripts/run_with_env.py python -m pytest

# ❌ WRONG - Misses local guidata/plotpy
python -m pytest
```

### Testing

```powershell
# Run all tests (fast, no GUI)
python scripts/run_with_env.py python -m pytest --ff

# Run GUI-assisted validation tests (visual checks)
python scripts/run_with_env.py python -m pytest --gui

# Run specific test module
python scripts/run_with_env.py python -m pytest sigima/tests/signal/processing_unit_test.py

# Coverage
python scripts/run_with_env.py python -m coverage run -m pytest sigima
python -m coverage html
```

**Test Organization**:
- `tests/common/`: ROI, validation, worker, title formatting
- `tests/signal/`: Signal processing tests
- `tests/image/`: Image processing tests
- `tests/io/`: I/O format tests

**Pytest Configuration** (`conftest.py`):
- `env.execenv.unattended = True` (no GUI by default)
- `set_validation_mode(ValidationMode.STRICT)` for tests
- Custom flag: `--gui` enables visual validation

### Linting and Formatting

```powershell
# Ruff (preferred)
python scripts/run_with_env.py python -m ruff format
python scripts/run_with_env.py python -m ruff check --fix

# Pylint
python scripts/run_with_env.py python -m pylint sigima
```

### Translations

```powershell
# Scan and update .po files
python scripts/run_with_env.py python -m guidata.utils.translations scan \
    --name sigima --directory . --copyright-holder "DataLab Platform Developers" \
    --languages fr

# Compile .mo files
python scripts/run_with_env.py python -m guidata.utils.translations compile \
    --name sigima --directory .
```

## Core Patterns

### 1. Computation Functions with `@computation_function` Decorator

**All `sigima.proc` functions** use this decorator to enable dual calling conventions:

```python
from sigima.proc.contracts import EXACT, ReplayQualification
from sigima.proc.decorator import computation_function
import sigima.params


@computation_function(
    operation_id="sigima.signal.my_processing",
    contract_version=1,
    qualification=ReplayQualification(contract_version=1, comparison=EXACT),
)
def my_processing(src: SignalObj, p: MyParam) -> SignalObj:
    """Process signal with my algorithm.

    Args:
        src: Input signal
        p: Processing parameters

    Returns:
        Processed signal
    """
    dst = src.copy()
    # ... processing logic using p.param1, p.param2 ...
    return dst
```

**Dual calling style enabled by decorator**:

```python
# Style 1: DataSet parameter object (DataLab GUI style)
param = sigima.params.MyParam.create(param1=10, param2="value")
result = my_processing(src, param)

# Style 2: Expanded keyword arguments (script-friendly)
result = my_processing(src, param1=10, param2="value")
```

**Key Rules**:
- Parameter class MUST be a `guidata.dataset.DataSet` subclass
- Always re-export parameter classes in `sigima.params` module
- Export computation functions in `__all__` of their module AND in `sigima/proc/{signal|image}/__init__.py`
- Every public computation function declares an operation contract (see below)

### 1b. Operation Contracts (Versioned, Replayable Identity)

Every public computation function declares its contract next to it:

```python
from sigima.proc.contracts import EXACT, ReplayQualification


@computation_function(
    operation_id="sigima.signal.my_processing",  # stable, written in clear
    contract_version=1,  # 1 at the first declaration
    qualification=ReplayQualification(contract_version=1, comparison=EXACT),
)
def my_processing(src: SignalObj, p: MyParam) -> SignalObj: ...
```

Applications (DataLab, DataLab-Web, capsules) record `(operation_id, contract_version)` with each
computation and replay it later, possibly with another Sigima version: a replay requires the same
identifier and version, otherwise it is refused explicitly.

**Versioning rule (mandatory)**:
- **Increase `contract_version` (and the version of its `ReplayQualification`) in the same change
  whenever a modification of a computation function changes the result it returns**: new, removed
  or renamed parameters, different defaults, different outputs, a different result for the same
  inputs (even for unusual inputs only, e.g. mixed real/complex or `float32`/`float64` data), or
  inputs that were accepted and are now refused.
- This is **independent of the releases of DataLab or of any other application**: Sigima is a
  reference of its own. Never postpone or skip an increase because an application is not released
  yet.
- Do **not** increase it only when the result cannot change: inputs previously refused (error) are
  now accepted; refactoring, performance or messages without effect on the result; or the change is
  entirely covered by a versioned rule of the execution context (`IMAGE_ROI_CONVENTION`, X-alignment
  policies), whose version is increased instead.
- Historical one-off exception: Sigima 1.4.0 kept version 1 for most contracts although results changed since 1.3.0 (contracts just published, not used yet); the 16 contracts changed afterwards in 1.4.0 are at version 2 (see `doc/release_notes/release_1.04.md`). It does **not** apply to later changes.
- Keep the identifier when renaming or moving a function (use `aliases` if it must change).

Full rules: `doc/contributing/guidelines.rst` (section "Operation contracts"); user documentation:
`doc/user_guide/contracts.rst`.

### 2. Object Model: `SignalObj` and `ImageObj`

**Core attributes**:

```python
# SignalObj
signal.x  # X coordinates (1D NumPy array, float64)
signal.y  # Y data (1D NumPy array, float64)
signal.dx, signal.dy  # Optional uncertainties
signal.xydata  # NumPy array with two rows (x, y), or four with uncertainties
signal.set_xydata(x, y, dx=None, dy=None)

# ImageObj
image.data  # 2D NumPy array (various dtypes)
image.x0, image.y0, image.dx, image.dy  # Pixel coordinates
image.metadata  # Dict for labels, units, etc.

# Common to both
obj.roi  # List of ROI objects (SegmentROI, RectangularROI, etc.)
obj.get_data(roi_index=None)  # Extract data with optional ROI mask
obj.copy()  # Deep copy with metadata
```

**Data type enforcement**:
- `SignalObj`: Automatically converts integer X/Y arrays to `float64` for computational precision
- `ImageObj`: Preserves original dtype (uint8, uint16, float32, etc.) for image operations

### 3. Parameter Classes: `guidata.dataset.DataSet`

**All computation parameters** inherit from `guidata.dataset.DataSet`:

```python
import guidata.dataset as gds


class MyParam(gds.DataSet):
    """My processing parameters."""

    param1 = gds.IntItem("Parameter 1", default=10, min=1, max=100)
    param2 = gds.ChoiceItem(
        "Method", (("method1", "Method 1"), ("method2", "Method 2")), default="method1"
    )


# Script-friendly instantiation with the `create()` class method of `DataSet`
param = MyParam.create(param1=20, param2="method2")
```

**Conventions**:
- Use the `create()` class method inherited from `DataSet` for script-friendly instantiation (do not override it)
- Export in `sigima.params` for centralized import
- Use descriptive docstrings (shown in DataLab GUI)

### 4. Title Formatting System

**Computation results need titles**. Computation functions create their result object with `dst_1_to_1()`, `dst_2_to_1()` or `dst_n_to_1()` (from `sigima.proc.base`), which format its title with the default title formatter:

```python
from sigima.proc.base import dst_1_to_1


# In computation function
@computation_function(
    operation_id="sigima.signal.my_processing",
    contract_version=1,
    qualification=ReplayQualification(contract_version=1, comparison=EXACT),
)
def my_processing(src: SignalObj, p: MyParam) -> SignalObj:
    dst = dst_1_to_1(src, "my_processing", f"p1={p.param1}, p2={p.param2}")
    # ... processing ...
    return dst
```

**Title formatters** (`sigima.proc.title_formatting`), selected with `set_default_title_formatter()`:
- **`SimpleTitleFormatter`**: Default, human-readable titles → `"Normalize Result (ref=maximum)"`
- **`PlaceholderTitleFormatter`**: Used by DataLab, with placeholders resolved later to object identifiers → `"normalize({0})|ref=maximum"`

### 5. ROI (Region of Interest) System

**Types of ROI**:
- **Signal**: `SegmentROI` (X interval)
- **Image**: `RectangularROI`, `CircularROI`, `PolygonalROI`

**Using ROIs in processing**:

```python
# Get data masked by ROI
data = obj.get_data(roi_index=0)  # First ROI
data = obj.get_data()  # All data (no ROI)

# ROI iteration
for roi_index, roi in enumerate(obj.roi):
    masked_data = obj.get_data(roi_index)
    # ... process masked_data ...
```

**ROI creation in detection functions**:

```python
from sigima.enums import DetectionROIGeometry
from sigima.objects import create_image_roi_around_points

# Automatically create ROIs around detected features
coords = np.array([[10.0, 20.0], [30.0, 40.0]])  # Detected points (N×2 array)
rois = create_image_roi_around_points(coords, DetectionROIGeometry.RECTANGLE)
result.roi = rois  # Attach to result
```

## Common Tasks

### Adding a New Signal Processing Function

**Complete workflow**:

1. **Implement in `sigima/proc/signal/processing.py` (or appropriate module)**:

```python
from sigima.proc.base import dst_1_to_1
from sigima.proc.contracts import EXACT, ReplayQualification
from sigima.proc.decorator import computation_function
import sigima.params


@computation_function(
    operation_id="sigima.signal.my_feature",
    contract_version=1,
    qualification=ReplayQualification(contract_version=1, comparison=EXACT),
)
def my_feature(src: SignalObj, p: MyFeatureParam) -> SignalObj:
    """Apply my feature to signal.

    Args:
        src: Input signal
        p: Feature parameters

    Returns:
        Processed signal
    """
    dst = dst_1_to_1(src, "my_feature", f"thresh={p.threshold}")
    # Processing logic using src.x, src.y
    dst.y = apply_my_algorithm(src.y, p.threshold)
    return dst
```

2. **Define parameter class in same file**:

```python
class MyFeatureParam(gds.DataSet):
    """Parameters for my feature."""

    threshold = gds.FloatItem("Threshold", default=0.5, min=0, max=1)
```

3. **Export in `sigima/proc/signal/__init__.py`**:

```python
from sigima.proc.signal.processing import my_feature, MyFeatureParam

__all__ = [
    # ... existing exports ...
    "my_feature",
    "MyFeatureParam",
]
```

4. **Re-export parameter in `sigima/params.py`**:

```python
from sigima.proc.signal import MyFeatureParam

__all__ = [
    # ... existing params ...
    "MyFeatureParam",
]
```

5. **Add tests in `sigima/tests/signal/`**:

```python
import sigima.proc.signal as sips
import sigima.params
from sigima.tests.data import get_test_signal


@pytest.mark.validation
def test_my_feature():
    """Test my_feature processing."""
    src = get_test_signal("paracetamol.txt")
    p = sigima.params.MyFeatureParam.create(threshold=0.5)
    result = sips.my_feature(src, p)

    assert result is not None
    assert len(result.y) == len(src.y)
    # Add assertions checking result correctness
```

6. **Document in Sphinx** (if public API):

```python
# Docstring already makes it appear in API docs
# Add usage example in doc/examples/ if complex
```

7. **Prove the replay qualification**: the `@pytest.mark.validation` test is required; run
   `python scripts/run_with_env.py python -m pytest --qualification-report=report.json` (fails if a
   declared qualification is not proven). Declare a tolerance only when justified (see guidelines).

### Modifying an Existing Computation Function

Checklist (see "Operation Contracts" above):

1. **Can the result change?** (values, outputs, defaults, parameters, accepted inputs) If yes:
2. **Increase `contract_version`** and the `contract_version` of its `ReplayQualification` in the
   same change, whatever the releases of DataLab or other applications.
3. **Update reference cases deliberately** and explain the scientific reason (never to make a test
   pass).
4. **Run the qualification report** (`--qualification-report=report.json`).
5. **Release notes**: describe the change and list the contracts whose version was increased.
6. **Downstream**: provenance tests of applications that check a contract version (e.g. DataLab
   `datalab/tests/features/common/provenance_*_test.py`) must follow.

No increase when the result cannot change (previously refused inputs now accepted, refactoring
without effect) or when the change is entirely covered by a versioned rule of the execution context
(increase that rule's version instead).

### Adding Low-Level NumPy Functions to `tools`

**When to use `tools` vs `proc`**:
- Use `tools` for **pure NumPy/SciPy algorithms** that don't need object context
- Use `proc` for functions that need **metadata, ROI, or object operations**

**Example**:

```python
# sigima/tools/signal/myalgorithm.py
import numpy as np
from sigima.tools.checks import check_1d_array


def my_numpy_function(y: np.ndarray, threshold: float) -> np.ndarray:
    """Low-level algorithm operating on NumPy arrays.

    Args:
        y: 1D NumPy array
        threshold: Processing threshold

    Returns:
        Processed array
    """
    check_1d_array(y)  # Input validation
    # ... pure NumPy processing ...
    return result
```

**Export in `sigima/tools/signal/__init__.py`** and document intended usage.

### Handling Integer Signal Data

**Issue**: Integer arrays cause precision loss in computations.

**Solution**: Sigima automatically converts to `float64`:

```python
# This is handled automatically now
signal = create_signal("Integer data", x=np.array([1, 2, 3]), y=np.array([10, 20, 30]))  # int arrays
# Internally converted to float64

# Validation: If you need strict float checks
from sigima.tools.checks import check_1d_array

check_1d_array(y)  # Allows float dtypes, raises for invalid types
```

### Working with ROI Boundaries

**Issue**: ROI extending beyond image causes `ValueError`.

**Solution**: Use `get_data()` which automatically clips:

```python
# Safe: Handles ROI clipping automatically
data = image.get_data(roi_index=0)

# Manual clipping (if needed in tools)
y0 = max(0, roi.y0)
y1 = min(image.data.shape[0], roi.y1)
x0 = max(0, roi.x0)
x1 = min(image.data.shape[1], roi.x1)
```

## Coding Conventions

### Type Annotations

```python
from __future__ import annotations

import numpy as np
from sigima.objects import SignalObj


def process(src: SignalObj, threshold: float) -> SignalObj:
    """Use forward references via __future__ import."""
    pass
```

### Docstrings

**Google-style** with Args/Returns:

```python
def my_function(x: np.ndarray, param: int) -> np.ndarray:
    """One-line summary.

    Longer description if needed.

    Args:
        x: Input array description
        param: Parameter description

    Returns:
        Output array description

    Raises:
        ValueError: When input is invalid
    """
```

For continued lines in enumerations (args, returns), indent subsequent lines by 1 space:

```python
def compute_feature(obj: SignalObj, param: MyParam) -> SignalObj:
    """Compute feature on signal.

    Args:
        obj: Input signal object
        param: Processing parameters, with a very long description that
         continues on the next line.

    Returns:
     Processed signal object
    """
```

### Imports

**Order**: Standard → Third-party → Sigima

```python
from __future__ import annotations

import numpy as np
import scipy.signal as sps
from guidata.dataset import DataSet

from sigima.objects import SignalObj
from sigima.proc.decorator import computation_function
from sigima.tools.checks import check_1d_array
```

### Module Exports

**Always define `__all__`**:

```python
__all__ = [
    "my_function",
    "MyParam",
    "AnotherFunction",
]
```

## Integration with DataLab

Sigima functions are **consumed by DataLab processors**:

1. **Sigima** implements computation: `sigima.proc.signal.my_feature()`
2. **DataLab** registers in processor: `self.register_1_to_1(sips.my_feature, ...)`
3. **DataLab** adds to menu: `self.processing_menu.addAction(act)`

**Testing flow**:
1. Test in **Sigima unit tests** (headless, fast)
2. Test in **DataLab integration tests** (GUI, full workflow)

## Key Files Reference

| File | Purpose |
|------|---------|
| `sigima/__init__.py` | Top-level exports (`SignalObj`, `ImageObj`, convenience functions) |
| `sigima/params.py` | Centralized parameter class exports (re-exports from `proc`) |
| `sigima/objects/signal/object.py` | `SignalObj` implementation |
| `sigima/objects/image/object.py` | `ImageObj` implementation |
| `sigima/proc/decorator.py` | `@computation_function` decorator system |
| `sigima/proc/contracts/` | Operation contracts: registry, codec, execution, replay qualification |
| `doc/contributing/guidelines.rst` | Contract rules (identifiers, version increases, qualification) |
| `sigima/proc/signal/processing.py` | Signal processing functions (normalize, calibrate, etc.) |
| `sigima/proc/image/detection.py` | Image detection (blobs, peaks, contours) |
| `sigima/tools/checks.py` | Input validation (`check_1d_array`, `check_2d_array`) |
| `scripts/run_with_env.py` | Environment loader (always use for commands) |
| `.env` | Local PYTHONPATH for development |

## VS Code Tasks

`.vscode/tasks.json` provides shortcuts:

- **🧽🔦 Ruff**: Format + lint
- **🚀 Pytest**: Run tests (`--ff` flag)
- **📚 Compile translations**: Build .mo files
- **🔎 Scan translations**: Update .po files

## Release Classification

**Bug Fix** (1.0.x):
- Fixes incorrect behavior (e.g., ROI boundary clipping)
- Restores expected functionality (e.g., integer array conversion)
- Adds missing capability that should have existed (e.g., `replace_x_by_other_y`)

**Feature** (1.x.0):
- Entirely new computation type (e.g., new parametric images)
- New analysis methods

**Contract versions are independent of this classification**: a bug fix that changes the result
of a computation function increases its `contract_version` too.

## Release Notes Guidelines

**Location**: `doc/release_notes/release_MAJOR.MINOR.md` where MINOR is zero-padded to 2 digits (e.g., `release_1.00.md` for v1.0.x, `release_1.04.md` for v1.4.x).

### Dependency Version Tracking (`Requirements` section)

Every new release entry in the release notes must include a dedicated **`### Requirements ###`** section tracking minimum version updates from `pyproject.toml` (`requires-python`, `[project.dependencies]`, and relevant `[project.optional-dependencies]`).

Distinguish three categories of dependencies (include only categories relevant to the release / project):

1. **DataLab-Platform** (`datalab-platform` ecosystem packages): `Sigima`, `SigimaX`, `datalab-capsule` (not applicable for Sigima, which has no upstream DataLab-Platform dependency)
2. **PlotPyStack**: `guidata`, `PlotPy`, `PythonQwt` (for Sigima: `guidata` ≥ 3.17.0, optional `plotpy`)
3. **Third-party** (and Python runtime): `Python` (`requires-python`), `NumPy`, `SciPy`, `scikit-image`, `pandas`, `PyWavelets`, `imagecodecs`, `packaging`, `makefun`, `opencv-python-headless`, `plotly`, etc.

**Rules**:
- Whenever a minimum required version is bumped or a dependency is added/updated in `pyproject.toml`, document it in the release's `### Requirements ###` section, grouped/distinguished according to these three categories, and briefly state the user-visible reason for the update.
- Keep `requirements.txt` and `doc/requirements.rst` synchronized with `pyproject.toml` (via `python -m guidata.utils.genreqs all`), along with the French documentation `.po` catalogs.

**Example**:
```markdown
### Requirements ###

* **PlotPyStack**:
  * guidata ≥ 3.17.0 is now required: importing Sigima no longer fails when a translation catalog is corrupted (messages fall back to English).
* **Third-party**:
  * Python ≥ 3.10 is now required. Python 3.9 users must keep an earlier compatible release.
```

## Releasing

Follow [RELEASING.md](../RELEASING.md). **Never create a GitHub release by hand** (with `gh release create` or from the GitHub web page): pushing a tag `vX.Y.Z` (on `main`) or `vX.Y.Z-rcN` makes `.github/workflows/release.yml` (based on the shared [release actions](https://github.com/DataLab-Platform/release-actions)) create a draft release, and only publishing that draft uploads to PyPI (or TestPyPI). Each final version needs a `## Sigima Version X.Y.Z ##` section in `doc/release_notes/release_X.YY.md`: it becomes the description of the GitHub release.

## Getting Help

- **Documentation**: https://sigima.readthedocs.io/
- **Issues**: https://github.com/DataLab-Platform/Sigima/issues
- **DataLab Integration**: https://datalab-platform.com/

---

**Remember**: Always use `scripts/run_with_env.py`, test headlessly with pytest, export all parameters through `sigima.params`, and increase `contract_version` whenever a change modifies the result of a computation function.
