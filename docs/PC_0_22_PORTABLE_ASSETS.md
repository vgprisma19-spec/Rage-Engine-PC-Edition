# RAGE PC 0.22 — Portable Assets and Pipeline Reliability

## Starting point

RAGE PC 0.21 already contains the Assimp-based model import pipeline documented in
`PC_0_21_ASSET_PIPELINE_UI_SCRIPTING_CLOUDS.md`. This milestone does not reimplement
FBX, glTF/GLB, USD, OBJ, DAE, X3D or the built-in VRML97 reader.

## 0.22.0 implementation slice

### Portable asset directory packages

- Copy an entire asset directory while preserving its relative directory layout.
- Reject unsafe destination paths and source/destination overlap.
- Reject symbolic links instead of following paths outside the package.
- Generate `rage-assets.manifest.json` only after all package files have been copied.
- Record each relative path, byte size and FNV-1a 64-bit checksum.
- Validate package manifests, reject duplicate or traversal paths, and detect missing, truncated or modified files.
- Keep the existing single-file cooker API intact.

The checksum is intended to detect accidental changes or corruption. FNV-1a is not a cryptographic authenticity or tamper-proofing mechanism.

### Diagnostic logging integration

- Compile the existing thread-safe Logger into `rage_core`.
- Add a dedicated CTest target for file creation, severity filtering and concurrent writers.
- Use runtime checks rather than `assert`, so tests remain active in Release builds.

### CI and handoff

- Run the Windows x64 workflow for pushes to the 0.22 feature branch family as well as main.
- Keep the existing Vulkan shader compilation, editor build, complete CTest run and build artifact upload.
- A successful CI run validates compilation and automated tests. Manual Windows/GPU testing is still required for viewport rendering and editor workflows.

## Follow-up work

1. Resolve and package external dependencies discovered during model import, including glTF URI resources, OBJ/MTL references and common texture sidecars.
2. Make imported asset references project-relative rather than dependent on absolute paths from the source computer.
3. Add import reports with missing-resource diagnostics and reimport/change detection.
4. Add an asset database and deterministic cooking for runtime builds.

These follow-ups must preserve backward compatibility with existing `.ragescene` files and keep the current importer behavior intact.
