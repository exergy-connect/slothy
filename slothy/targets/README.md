# SLOTHY Architecture and Microarchitecture models

This directory contains experimental architecture and microarchitecture models.

Currently, the following architectures have experimental support:

* Armv8.1-M (mostly focused on Helium SIMD instructions)
* AArch64 (scalar and Neon, yet incomplete)
* RK3588 NPU projections (task-level pseudo-architecture `rknpu`)

The following microarchitectures have experimental support:

* Cortex-M55 (Armv8.1-M+Helium)
* Cortex-M85 (Armv8.1-M+Helium)
* Cortex-A55 (AArch64): Largely complete and accurate
* Cortex-A72 (AArch64)
* Cortex-A76 (AArch64): FP32/FP16-widening NEON forms calibrated on RK3588S; otherwise the Neoverse N1 model
* RK3588 NPU (rknpu): six CPU workers and three NPU cores, calibrated on an Orange Pi 5B
