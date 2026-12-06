# Python verification receipt

The full evaluator entrypoint passed38/38 scripts in213.24 seconds. Three later-added scripts passed separately: public-Qwen replay11/11 tests, immutable Nemotron evidence4/4, and fixed GSM baselines2/2. Together these runs cover the41-script inventory recorded in RECEIPT.json. The receipt binds source hashes and records changes observed during the full run. It is a local Python3.12 verification with the pinned CI package versions; it does not assert that remote CI ran or that GPU hardware was tested.

The compressed full log includes the tiny-model CPU equivalence checks, HF transport and scientific validators, hybrid smoke controls, bounded scheduler tests, math scoring tests and all legacy evaluator entrypoints.
