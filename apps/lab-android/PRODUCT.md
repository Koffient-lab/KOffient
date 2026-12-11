# Product

<!-- impeccable:product-schema 1 -->

## Platform

android

## Stack

Kotlin + Jetpack Compose (Material 3), KMP SDK, Rust Core and llama.cpp `b12199` through a C++ adapter.
Standalone Gradle project in `apps/lab-android/`; the implemented SDK module is `sdk/` inside that project.
Engine flags match the measured build: `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`, KleidiAI and OpenMP off.

## Users

The model team (MLOps) testing on-device LLMs by hand on a real phone, and the same people showing the result to the
SDK owner and other colleagues. Two jobs: (1) check how a model behaves on real requests (answers, tool calls,
Russian and English); (2) see what it costs on this phone (time to first token, tokens per second, memory, cache).

## Product Purpose

An internal lab app for Koffient: run the MVP models (IBM Granite-4.0-1B, Qwen3-0.6B, GGUF) on the phone through
llama.cpp, chat with them, call tools, and read the cost of every answer. Success: a request with six tools answers
in under a second once the prompt cache is warm, the numbers match the documented measurements, and a colleague can
pick the phone up and understand what they see without explanation.

## Positioning

It runs exactly the configuration the SDK will ship (same files, same engine build, KV q8_0, prompt cache kept in
memory and on disk) and shows its measured cost next to each answer, so what is seen in the app is what the SDK gets.

## Operating Context

OnePlus 9R (Snapdragon 870, Android 12) on a USB cable; models (0.4-0.9 GB) are pushed over adb into the app folder,
not bundled. Used in short sessions between and around benchmark runs; phone speed benchmarks are paused while it is
used. Shown to others on the phone itself.

## Capabilities and Constraints

- Model picker (files found in the app folder), chat with the model's own chat template from the GGUF.
- System prompt and tool list editor (preset: the six tools used in the measurements); parsed `<tool_call>` shown
  as a structured card, never executed blindly.
- Per answer: time to first token, prompt tokens reused from cache vs read anew, generation tokens/s.
- Session settings: KV cache f16 / q8_0, n_ctx, threads (default: number of big cores), greedy sampling.
- Prompt cache: prefix state kept in memory, saved to and restored from a file.
- Phone state: process memory, core clocks, thermal status.
- Generation runs on the CPU only (3 big cores, excluding the single prime core on OnePlus 9R); a long uncached prompt takes tens of seconds and the UI must make
  that wait legible.
- Undecided: ADPF (Performance Hint) toggle; side-by-side comparison of two models.

## Brand Commitments

Project name Koffient. UI language: Russian; technical terms (tok/s, KV, n_ctx, GGUF) stay as they are.
Visual direction (chosen 22.11 on the decision page): the category standard, a Material 3 chat, executed at full
craft without quirks. Quality bar: the Claude Android app.

## Evidence on Hand

Real measured numbers in `docs/models/` (METHODOLOGY.md, model cards). No fabricated benchmarks, users or claims.

## Product Principles

1. What you see is what ships: same model files, engine build and settings as the SDK requirements.
2. Every answer carries its cost; numbers are measured, never estimated in the UI.
3. Waiting is honest: long prompt reads show progress and why, not a generic spinner.
4. Tool calls are inspected, not executed.
5. Readable to a colleague without a walkthrough.
