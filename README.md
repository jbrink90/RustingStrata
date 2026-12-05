# RustingStrata

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)

A pure-Rust inference engine for GGUF models, built for MoE models that do not fit in VRAM. The CUDA kernels are
compiled at run time with NVRTC, and the same kernels run on Vulkan: no C++ build step, no ggml. Experts that do not
fit in VRAM run on the CPU at the same time as the GPU work, and the expert placement adapts to the routing it sees.

Supported models: Qwen3, Qwen3-Next, Qwen3.5/3.6, Qwen3.8-Flash-Next, Recursive Flint, Gemma 4, DeepSeek-V4.1-Flash,
GLM-5.3-Flash, Hy4-flash, Inkling 2 Mini, Kolibri 1.1, GigaChat 4 and Ternary Bonsai 2. The architectures, the GGUF types and the notes for each model are in
[docs/MODELS.md](docs/MODELS.md).

Version 1.4.6.

## Numbers

Qwen3.6-35B-A3B on an RTX 3060 12 GB (Ryzen 5 7600X, 32 GB RAM), CUDA, greedy, against llama.cpp tuned for the same
file. Neither file fits in VRAM.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), decode after a 4K prompt | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, prefill of a 4K prompt | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), decode after a 4K prompt | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, prefill of a 4K prompt | 2216 tok/s | ~2236 |

### Many users at once

`serve --parallel N` decodes the requests together in one batched forward (CUDA). Same machine, same load script
(`tools/loadtest.py`: N streamed chats at once, 128 reply tokens each, greedy), total decode tok/s:

| Clients | Qwen3-4B, RustingStrata (Q4_K_M) | Qwen3-4B, vLLM 0.33 (bf16) | Qwen3.6-35B-A3B UD-Q5_K_M, RustingStrata |
|---:|---:|---:|---:|
| 1 | 91.3 | 36.7 | 49.0 |
| 4 | 228.1 | 139.9 | 88.9 |
| 16 | 799.0 | 520.1 | 100.7 |
| 64 | 1698 | 1688-1765 | 129.3 |

vLLM runs bf16 weights and RustingStrata Q4_K_M, so the dense columns are not like for like. The 27 GB MoE file does
not fit on the 12 GB card, so vLLM was not run on it. RustingStrata reads each expert once for all requests of a step,
runs the experts that are not in VRAM on the CPU, and keeps slot state that does not fit in VRAM in RAM. The MoE
column moves by about 30% between runs on this machine (the 27 GB file is read through a 30 GB page cache).

The method, the ranges, Vulkan, the other models and the quality checks are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

Windows (PowerShell; installs to `%LOCALAPPDATA%\Programs\RustingStrata`, adds it to PATH and makes a Start menu
entry that opens the chat page):

```powershell
irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 | iex
```

Linux x86_64 (installs to `~/.local/bin`):

```sh
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh
```

Arch Linux: `yay -S rustingstrata-bin` (AUR). Or download a binary from the
[releases page](https://github.com/RustingStudio/RustingStrata/releases), or build it (Rust 2024 edition; on Windows
install the Visual Studio C++ Build Tools first):

```sh
cargo build --release    # the binary is target/release/rustingstrata
```

Then `rustingstrata serve --gpu --open` opens the chat page, which downloads models, and `rustingstrata interface`
asks a few questions in the terminal. `rustingstrata update` replaces the binary with the newest release (`--check`
only says whether one is out); `serve` prints a line at start when a newer release is out. A binary installed by a
package manager (the AUR package) is updated with that package manager.

To uninstall, delete the binary and the data folders. The models folder can be large; keep it if other tools use
the files.

- Linux: `rm ~/.local/bin/rustingstrata` (AUR: `yay -R rustingstrata-bin`), then `rm -r ~/.cache/rusting_strata`
  (kernels, calibration, expert profiles) and `~/.local/share/rusting_strata` (downloaded models, usage stats).
- Windows (PowerShell): delete `%LOCALAPPDATA%\Programs\RustingStrata`, `%LOCALAPPDATA%\rusting_strata` and the
  Start menu entry, then remove the first folder from the user PATH:

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata", "$env:LOCALAPPDATA\rusting_strata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

`XDG_CACHE_HOME`/`XDG_DATA_HOME` or `--models-dir` move these folders; delete them where you pointed them. Models that
the chat page found in the Hugging Face or llama.cpp cache stay there.

A GPU run needs one of:

- an NVIDIA driver with the CUDA NVRTC library (loaded at run time). Volta (sm_70), Turing (sm_75) and Ampere or newer
  (sm_80+) work; CUDA 13 dropped Volta, so a V100 needs the 12.x toolkit. Pascal and older use Vulkan.
  The library is found by name (`libnvrtc.so`; on Windows `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll`, on `PATH` or
  under `%CUDA_PATH%\bin`); `STRATA_NVRTC` names another file. Without it the run falls back to Vulkan.
- a Vulkan 1.3 driver with shaderFloat64, int8/16/64 and subgroup size 32 or a fixed 64 (tested on RTX 3060, Radeon VII
  and V100; a user runs Inkling 2 Mini on an Intel Arc B580; a driver without one of these features is refused at
  start with the list of what it lacks).
- for `--backend hip`: a ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`), also loaded at run time; the
  kernels are compiled for the card's `gfx` target on first use. Experimental — status, numbers and limits are in
  [docs/HIP.md](docs/HIP.md).

`--gpu` picks CUDA when it loads, else Vulkan; `--backend` chooses (`cuda`, `vulkan` or `hip`). The first CUDA run compiles the kernels (~15 s) and
caches them. Every GPU tried so far is in [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md).

## Quick start

Run `rustingstrata` with no arguments (double-click `rustingstrata.exe` on Windows). It starts a server on
http://127.0.0.1:8080 and opens a chat page that downloads models from Hugging Face and switches between the ones in
your models folder. Any app that takes an OpenAI-compatible address (Open WebUI, Jan, SillyTavern, code editors) can
use `http://127.0.0.1:8080/v1`.

`rustingstrata interface` asks for the model, the mode (terminal chat, chat page, API server, speed test), GPU or CPU,
which GPUs (every NVIDIA card by default), the context length and the address, prints the command these make and runs it.

With flags:

```sh
M=path/to/model.gguf

rustingstrata calibrate --model $M --dry-run  # preview the workload matrix and knob space
rustingstrata calibrate --model $M     # once per model and machine: best chunk, MTP drafts, short threshold
rustingstrata chat --model $M --gpu    # --think for thinking mode, --temp 0.7 to sample
rustingstrata generate --model $M --gpu --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --gpu --addr 127.0.0.1:8080
rustingstrata bench --model $M --gpu --pp 512,4096 --tg 128
```

Without `--gpu` the model runs on the CPU reference, which is slow and meant for checking; `--fast-cpu` runs the
CPU with integer kernels instead, the mode for a machine without a usable GPU (see
[USAGE.md](docs/USAGE.md#flags)). DeepSeek, GLM, Hy4 and Inkling 2 open the GPU by themselves.

## Docs

- [USAGE.md](docs/USAGE.md): flags, the chat page and MCP tools, the OpenAI and Anthropic APIs, prompt caching,
  several GPUs.
- [CALIBRATION.md](docs/CALIBRATION.md): the budgeted search, task corpora, the `spec` sweep and the JSON file.
- [MODELS.md](docs/MODELS.md): supported architectures and GGUF types, notes and caveats for each model.
- [BENCHMARKS.md](docs/BENCHMARKS.md): every model against llama.cpp; older runs are in the
  [benchmark history](docs/README.md#benchmark-history).
- [HOSTING.md](docs/HOSTING.md): running a server for other people.
- [SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md) and [AMD.md](docs/AMD.md): the GPUs tried so far and AMD notes.
- [VISION.md](docs/VISION.md): image input. [LORA.md](docs/LORA.md): LoRA adapters.
- [ROADMAP.md](ROADMAP.md): what is planned next, by section; ideas from users are welcome.

## Development

```sh
cargo test --release                      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra "--gpu" --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

Source map: `src/gguf.rs` (file reader), `src/quant/` (dequantization), `src/model.rs` (CPU reference forward),
`src/cuda/` and `src/vulkan/` (GPU kernels, behind `src/backend.rs`), `src/gpu_model.rs` (GPU forward),
`src/expert_cache.rs` (expert placement), `src/deepseek/`, `src/glm/`, `src/hy4/`, `src/inkling2/` and `src/gemma4/`
(the models with their own forward), `src/serve.rs` (HTTP), `src/chat.rs` (chat templates and tool calls),
`src/main.rs` (CLI).


## Experimental: Compact Tool Protocol

**Branch:** `feature/compact-tool-protocol`  
**Status:** Experimental — Phase 1 implemented and benchmarked

### Overview

The Compact Tool Protocol is an experimental enhancement to RustingStrata designed to reduce the context overhead associated with LLM tool calling.

Traditional OpenAI-compatible tool calling provides language models with complete function definitions, including descriptions, JSON parameter schemas, argument types, and validation constraints. While this enables structured tool invocation, it also introduces substantial prompt overhead—particularly in agentic environments where dozens or hundreds of tools may be registered but only a small subset is relevant to any individual request.

This project explores a different approach:

**What if the inference runtime, rather than the language model, assumed greater responsibility for understanding and enforcing tool contracts?**

Instead of transmitting complete tool schemas into the model's context, RustingStrata presents a compact directory describing the available capabilities. The model selects a tool and proposes its arguments, while RustingStrata validates and normalizes that response against the original tool definitions.

The result is a smaller model-facing interface without requiring downstream applications to adopt a new tool-calling API.

### Design Philosophy

The implementation separates tool calling into three responsibilities:

1. **The language model determines intent.** It receives a compact description of available capabilities and decides whether a tool is necessary.
2. **RustingStrata enforces the contract.** The inference server retains the complete tool definitions, validates proposed calls, and performs narrowly scoped deterministic normalization.
3. **The application harness executes the operation.** OpenClaw, MCP clients, or other applications continue receiving conventional OpenAI-compatible `tool_calls` and remain responsible for authorization and execution.

This separation reduces the amount of operational information the model must process while preserving the structured interface expected by existing clients.

### How It Works

```text
                    Application / Agent Harness
                               |
                     Tool definitions + query
                               |
                               v
                         RustingStrata
                               |
                   +----------------------+
                   | Compact Tool Protocol|
                   |                      |
                   | Retain full schemas  |
                   | Generate directory   |
                   +----------------------+
                               |
                               v
                         Language Model
                               |
                    Compact tool proposal
                               |
                               v
                         RustingStrata
                               |
                   +----------------------+
                   | Validate tool name   |
                   | Validate arguments   |
                   | Normalize safe forms |
                   | Reject invalid calls |
                   +----------------------+
                               |
                               v
                     Standard OpenAI tool_calls
                               |
                               v
                    Application / Agent Harness
                               |
                         Tool execution
```

The server does not execute tools or introduce new external service dependencies.

### Enabling the Protocol

The compact protocol is explicitly opt-in through an extension to the OpenAI-compatible chat-completions request:

```json
{
  "model": "local-agent",
  "messages": [
    {
      "role": "user",
      "content": "Search the web for RustingStrata benchmarks."
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "web_search",
        "description": "Search the web.",
        "parameters": {
          "type": "object",
          "properties": {
            "query": {
              "type": "string"
            }
          },
          "required": ["query"]
        }
      }
    }
  ],
  "x_strata_tool_protocol": "compact-v1",
  "stream": false
}
```

Without `x_strata_tool_protocol`, RustingStrata continues using its existing native tool-calling implementation.

### Opt-in Phase 2 correction loop

Clients may also request bounded same-model correction after a known, unambiguous schema validation failure:

```json
"x_strata_tool_repair": { "enabled": true }
```

This defaults to one retry; `"max_retries": 2` is available for controlled experiments and is the hard maximum. The
feature applies only to compact-v1 on non-streaming main-engine text requests. It locks the initially selected allowed
tool, sends narrow schema-derived feedback, then validates the corrected arguments against the original schema. Missing
values are eligible only when a conservative check finds an explicit compatible value in the user's request. Unknown
tools, extra fields, malformed or ambiguous envelopes, quoted commands and unsupported schemas remain terminal. No tool
is executed by RustingStrata. Usage and inference timings include each completed attempt. Repair is disabled unless the
request opts in; `STRATA_COMPACT_DIAGNOSTICS=1` enables bounded, redacted failure logging.

Successful compact invocations return standard OpenAI-compatible `tool_calls` rather than exposing the experimental internal response format to downstream clients.

### Experimental Benchmark Results

The implementation was evaluated against the existing native tool-calling path using Qwen3 4B Instruct.

**Benchmark configuration:**

- Model: Qwen3-4B-Instruct-2507-Q5_K_M
- Hardware: NVIDIA GeForce RTX 3060 12 GB
- Tool catalog: 19 registered tools
- Scenarios: 24 distinct test cases
- Repetitions: 5 per scenario
- Total requests: 240 (120 per protocol)
- Tool execution: Mocked

| Metric | Native tool calling | Compact Tool Protocol |
|---|---:|---:|
| Strict accuracy | 95.8% (115/120) | **100% (120/120)** |
| HTTP errors | 0 | 0 |
| Average prompt tokens | 1,602.62 | **641.62** |
| Median prompt tokens | 1,601.50 | **640.50** |
| Median request latency | 1,446.01 ms | **836.50 ms** |
| Average request latency | 1,429.03 ms | **842.18 ms** |

**Observed improvements:**

- Approximately **60% fewer prompt tokens** per request.
- Approximately **42% lower median response latency** in this benchmark.
- No observed loss of tool-calling accuracy in the final test configuration.
- No HTTP errors across the 120 compact-protocol requests.

These measurements reflect a fixed benchmark suite using one model and simulated tool operations. They should not be interpreted as proof of universal accuracy, production reliability, or equivalent performance across all inference backends.

### Implementation Achievements

The initial prototype demonstrates several capabilities:

**Reduced context overhead**

Full parameter schemas remain available to RustingStrata for validation but are not reproduced in their entirety in the model-facing compact directory.

**Backward-compatible responses**

The server translates valid compact proposals into conventional OpenAI-compatible tool calls, allowing clients to continue using their existing response-handling logic.

**Deterministic argument normalization**

The parser supports narrowly defined repairs for observed model-output patterns, including omitted input for zero-argument tools, supported file-tool action forms, and bare-string arguments when a registered schema contains exactly one required string field.

**Fail-closed validation**

Unknown tools, unexpected fields, ambiguous string arguments, and unsupported schema constructs are rejected rather than silently interpreted or executed.

**Improved tool-selection behavior**

The benchmark included ordinary conversation, argument generation, tool selection, quoted command examples, and attempts to induce unintended tool calls. The final implementation passed the tested scenarios, including previously problematic quoted-tool cases.

**Optional diagnostics**

Compact parse diagnostics can be enabled with:

```text
STRATA_COMPACT_DIAGNOSTICS=1
```

Diagnostics are disabled by default. When enabled, they provide bounded information about parsing failures, redact argument values, and suppress non-JSON output.

### Current Limitations

Phase 1 intentionally maintains a narrow scope.

The compact protocol currently supports non-streaming `/v1/chat/completions` requests on RustingStrata's shared main-engine inference path.

Streaming responses, Anthropic-compatible `/v1/messages`, constrained grammars, and separate `Runner::Own` backends are not yet supported by this experimental path.

Unsupported configurations and schema constructs fail closed. A secondary language model, semantic intent classifier, and general-purpose error-correction loop are not implemented.

Native tool calling remains the default and the compatibility baseline.

### Future Research

This branch establishes the foundation for exploring a broader hypothesis:

**Tool execution contracts should be owned and enforced by software, while language models should receive only the information necessary to select and request capabilities.**

Potential subsequent phases include:

- Targeted error feedback and bounded correction attempts.
- Optional CPU-resident small language models for repairing ambiguous tool proposals.
- Progressive disclosure of argument requirements.
- Larger tool catalogs and more diverse adversarial benchmark scenarios.
- Multi-turn tool-use evaluation with real tool results.
- Streaming and additional backend compatibility.
- Measuring total end-to-end context usage, including correction overhead.

A small secondary model—potentially in the 135M–500M parameter range—could eventually serve as a tool-call interpretation coprocessor. Such a model would propose repairs without independently authorizing or executing actions.

This remains a research direction rather than an implemented capability.

### Project Significance

The Compact Tool Protocol demonstrates that full tool schemas are not necessarily required inside the model's inference context to achieve reliable structured tool calling.

In the tested environment, delegating contract validation and limited normalization to the inference runtime reduced prompt consumption by approximately 60% while maintaining compatibility with conventional OpenAI tool responses.

For local models with constrained context windows, agentic workloads, or limited inference resources, this architecture offers a promising direction for reducing token overhead without sacrificing the flexibility of external tool ecosystems.

**The central objective is not to make language models better at parsing JSON. It is to stop requiring language models to perform work that conventional software can handle more efficiently and deterministically.**


## License

RustingStrata is released under the [RustingStrata License 1.0](LICENSE.md). You may use, modify and distribute it,
including for commercial services, as long as you keep the license and credit Vasyl Trefilov as the original author.
You may not sell RustingStrata itself.
