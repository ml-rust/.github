# ml-rust

Machine learning infrastructure in Rust, from tensors to inference servers. The stack needs no Python runtime.

## Projects

| Project | What it does |
| --- | --- |
| [blazr](https://github.com/ml-rust/blazr) | Inference server for LLMs, speech, and embeddings. OpenAI and Anthropic compatible API. Runs on CPU, CUDA, and WebGPU. C API for apps. |
| [oxidizr](https://github.com/ml-rust/oxidizr) | LLM training for Mamba, MLA, MoE, and hybrid models. |
| [voxr](https://github.com/ml-rust/voxr) | Audio and speech on boostr: decoding, TTS, ASR, and VAD. |
| [vidr](https://github.com/ml-rust/vidr) | Video: codecs, hardware decode and encode, filters, and models on the GPU, as a library. |
| [containr](https://github.com/ml-rust/containr) | Media containers for vidr and voxr: MP4/MOV and Matroska/WebM, read and write. |
| [rav1r](https://github.com/ml-rust/rav1r) | AV1 encoder derived from rav1e, for vidr. Output stays bit-exact with upstream. |
| [compressr](https://github.com/ml-rust/compressr) | Model conversion and quantization between SafeTensors and GGUF. |
| [boostr](https://github.com/ml-rust/boostr) | ML framework on numr: attention, MoE, Mamba, quantization, model loaders. |
| [numr](https://github.com/ml-rust/numr) | Tensors, linear algebra, and FFT on CPU, CUDA, and WebGPU. |
| [solvr](https://github.com/ml-rust/solvr) | Scientific computing on numr: optimization, ODE and PDE solvers, statistics. |
| [aec-studio](https://github.com/ml-rust/aec-studio) | Desktop AEC and BIM studio on aecr, cadr, and dioxus-native. |
| [calibr](https://github.com/ml-rust/calibr) | Parametric 3D CAD, assembly, drawing, and FEA studio on cadr, femr, solvr, and numr. |
| [aecr](https://github.com/ml-rust/aecr) | Parametric BIM engine, IFC4.3 exchange, 5D cost, clash coordination, and CLI. |
| [cadr](https://github.com/ml-rust/cadr) | Exact B-Rep, NURBS, constraints, and hidden-line removal kernel on numr and solvr. |
| [ifcr](https://github.com/ml-rust/ifcr) | Streaming STEP and IFC4.3 reader, writer, and IDS validator. |
| [femr](https://github.com/ml-rust/femr) | Structural finite element analysis: beams, MITC4 and MITC3+ shells, Hex8 B-bar, laminates, LDLT, P-Delta, modal, and rebar design. |
| [cfdr](https://github.com/ml-rust/cfdr) | Continuum fluid dynamics and aerodynamics on numr: pressurized pipe/piston networks, MOC water hammer, Aero VLM, and GPU LBM. |
| [matlr](https://github.com/ml-rust/matlr) | Engineering materials, fluids, and surface-friction library for CAD, FEA, CFD, and BIM. |
| [symblr](https://github.com/ml-rust/symblr) | Static engineering vector symbol catalog and port metadata for P&ID, electrical, water, and GD&T diagrams. |
| [fieldr](https://github.com/ml-rust/fieldr) | Runtime-agnostic industrial OT protocol codecs: Modbus TCP/RTU, Siemens S7, PDU coalescing, and VTQ models. |
| [procr](https://github.com/ml-rust/procr) | Biochemical and chemical process engineering on numr: IWA ASM1 kinetics, Takacs 1D settling, and aeration transfer. |
| [scadar](https://github.com/ml-rust/scadar) | Open-source SCADA runtime, ISA-18.2 alarms, cryptographic WORM audit chain, SQLite historian, and browser-first HMI. |
| [hydr](https://github.com/ml-rust/hydr) | Hydraulic and stormwater modeling: 2D shallow water, infiltration, channels, ponds, and culverts. |
| [electr](https://github.com/ml-rust/electr) | Power system analysis: load flow, IEC 60909 short-circuit, protection, and single-line diagrams. |
| [mepr](https://github.com/ml-rust/mepr) | Building MEP solvers: thermal loads, pipe networks, duct sizing, and fire protection. |
| [splintr](https://github.com/ml-rust/splintr) | BPE, WordPiece, and SentencePiece tokenizers. Python bindings. |
| [regexr](https://github.com/ml-rust/regexr) | Regex engine with lookarounds and JIT, built for tokenization. |
| [nexar](https://github.com/ml-rust/nexar) | Distributed runtime with QUIC transport and collectives. |
| [treeboost](https://github.com/ml-rust/treeboost) | Gradient boosted decision trees for large tabular data. |
| [fluxbench](https://github.com/ml-rust/fluxbench) | Benchmarking with crash isolation and bootstrap statistics. |
| [venus](https://github.com/ml-rust/venus) | Reactive notebooks for Rust, stored as plain `.rs` files. |
| [axp](https://github.com/ml-rust/axp) | Open protocol that gives AI agents a sandbox to run code and tools. |
| [cargo-reclaim](https://github.com/ml-rust/cargo-reclaim) | Background companion to `cargo clean` for large Rust projects. |
| [ml-rust.github.io](https://github.com/ml-rust/ml-rust.github.io) | [Find the right Rust library or app](https://ml-rust.github.io) for your machine learning job, by real downloads and activity. |

## How they fit

```
numr
├── solvr
│   ├── cadr       geometry kernel
│   │   └── calibr      parametric 3D CAD, assembly, drawing, and FEA studio
│   ├── femr       structural FEA
│   ├── hydr       hydraulics
│   ├── electr     electrical power
│   ├── mepr       building MEP
│   ├── procr      process and wastewater kinetics
│   └── aecr       BIM engine, CLI, IFC4.3
│       └── aec-studio  desktop AEC/BIM studio
└── boostr
    ├── blazr      inference
    ├── oxidizr    training
    ├── voxr       speech
    ├── vidr       video
    └── compressr  conversion

matlr, symblr      shared materials and engineering symbol catalogs
fieldr             industrial OT wire codecs and VTQ models
scadar             SCADA runtime, WORM audit chain, historian, and HMI
splintr, regexr    tokenization, used by boostr and blazr
containr           media containers, for vidr and voxr
rav1r              AV1 encoder, for vidr
```

## Start

```bash
cargo install blazr --locked
blazr pull Qwen/Qwen2.5-0.5B
blazr list
blazr serve --model <name>
```

See the [blazr README](https://github.com/ml-rust/blazr#readme) for models, formats, and the API.
