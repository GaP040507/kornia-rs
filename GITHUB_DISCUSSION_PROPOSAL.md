# Quick Contribution Roadmap: Building GSOC Readiness

## My Goal
Become a reliable, consistent Kornia contributor by making **small, high-impact fixes** and building toward larger features.

---

## Phase 1: Immediate Quick Wins (Next 2-3 weeks)

I'm starting with **small, focused PRs** that remove friction from the codebase and prove reliability:

### Issue 1: Remove Duplicate Test Data Path (5 min PR)
**Files**: `kornia-py/tests/{test_warp.py, test_resize.py, test_io.py}`

**Problem**: All three test files duplicate:
```python
# TODO: inject this from elsewhere
DATA_DIR = Path(__file__).parents[2] / "tests" / "data"
```

**Solution**: 
1. Create `kornia-py/tests/conftest.py` with shared constant
2. Import from conftest in all three test files
3. Remove duplication + cleanup TODO

**Impact**: Improves test infrastructure, removes code smell  
**Risk**: Zero (pytest conftest.py is standard practice)

---

### Issue 2: Add AprilTag Family Getter (10 min PR)
**File**: `kornia-py/src/apriltag.rs` line 50

**Problem**: 
```rust
// TODO: Add getter for tag_families
```

**Solution**: 
Add a public getter method to `PyDecodeTagsConfig`:
```rust
#[getter]
pub fn tag_families_count(&self) -> usize {
    self.0.tag_families.len()
}
```

**Impact**: Makes AprilTag configuration inspectable from Python  
**Risk**: Minimal (3-line addition, follows existing pattern)

---

### Issue 3: Documentation Typo/Clarity Pass (15 min PR)
**Files**: Scan `README.md`, crate READMEs for minor clarity improvements

**Examples**:
- Missing periods in list items
- Unclear module descriptions
- Broken links to examples
- Outdated feature flags in docs

**Impact**: Improves first-time developer experience  
**Risk**: None (documentation-only)

---

## Phase 2: Medium Fixes (Weeks 3-4)

Once Phase 1 PRs merge, tackle slightly larger issues:

- Add missing unit tests to existing modules
- Improve error messages with more context
- Add missing `#[derive(...)]` implementations for better ergonomics
- Fix clippy warnings across crates

---

## Phase 3: Feature Direction (Weeks 5+)

**After proving consistency**, discuss larger features like:

### Proposed: Lightweight Detection Metadata Abstraction

Kornia excels at **algorithmic primitives** but lacks **unified detection types** to bridge inference results to frames—a real pain point for users coming from DeepStream/PyTorch:

**Current state**:
1. **AprilTag detections** are domain-specific
2. **VLM results** are heterogeneous (String vs enums)
3. **No frame-level container** for aggregating detections
4. **No batch wrapper** for video sequences

**Why this matters**:
- Users building video analytics (like my NVIDIA DeepStream background) need metadata flow
- Bridge between detector types without custom wrappers
- Solve the exact problem DeepStream's `NvDsObjectMeta`/`NvDsFrameMeta` handles

---

## Personal Context: Why I'm Building This

**Background**:
- 2+ years building real-time video AI systems at NVIDIA (DeepStream + TensorRT + CUDA)
- Transformer-based NLP expertise from NVIDIA Deep Learning Institute projects
- Deep understanding of metadata flow in streaming pipelines (GStreamer, batch/frame/object hierarchies)
- Transitioning to Rust for performance-critical CV—Kornia is the right fit

**My approach**:
1. Start small (prove reliability + consistency)
2. Fix existing issues + improve infrastructure
3. Build credibility via merged PRs
4. Propose larger features from a position of demonstrated competence
5. Target GSOC as a natural next step

---

## Proposed Detection Metadata Design (For Discussion)

**Only after Phase 1 completes**, I'd like to propose lightweight types in `kornia-image`:

```rust
/// Normalized bounding box [0, 1] coordinate space
#[derive(Clone, Copy, Debug)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Generic object detection result
#[derive(Clone, Debug)]
pub struct ObjectDetection {
    pub bbox: BoundingBox,
    pub confidence: f32,
    pub class_id: Option<u32>,
    pub label: Option<String>,
}

/// Frame-level detections (all detections on one frame)
#[derive(Clone, Debug, Default)]
pub struct FrameDetections {
    pub objects: Vec<ObjectDetection>,
    pub text_results: Option<String>,  // For VLM results
    pub frame_id: Option<u64>,
    pub timestamp: Option<f64>,
}

/// Batch-level detections (multiple frames)
#[derive(Clone, Default)]
pub struct BatchDetections {
    pub frames: Vec<FrameDetections>,
}
```

**Why this design**:
- ✅ Lightweight (minimal types)
- ✅ Extensible (objects + text + custom fields)
- ✅ Works with `TensorAllocator` (zero-copy compatible)
- ✅ Bridges AprilTag, VLM, custom detectors
- ✅ Python-friendly (PyO3 mapping is trivial)
