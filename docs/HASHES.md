# Artifact hashes

The challenge may ask for hashes that prove each component existed by 2027-01-15. These are SHA-256 sums of every model file bundled in the image, made with:

```bash
find models/MedCPT-Cross-Encoder models/llm -type f ! -path '*/.cache/*' | sort | xargs shasum -a 256
```

```
691a5ce0135045c12b8410af8d472ff8de864094df40ac9af418d6c644c7588d  models/MedCPT-Cross-Encoder/added_tokens.json
1f375c7e8081f043c99fdb9c80059c44ed757cce7b05d333b7f3c81b1b713a42  models/MedCPT-Cross-Encoder/config.json
61d5ccd48869e03500544525fc231641d7daa9ba267b202c82724750038dc1e0  models/MedCPT-Cross-Encoder/pytorch_model.bin
cb63d0cbbf45160dc9cd786a257759593b798ae0c72957011016dbc3972df4e4  models/MedCPT-Cross-Encoder/special_tokens_map.json
6e046044df8a2fcedb10607075dca187cae61d806c0d80a96c5b81017edc90c9  models/MedCPT-Cross-Encoder/tokenizer.json
25e63abb25f637aa24981117b13394370693dd7bc140903d95008599b3abc1a9  models/MedCPT-Cross-Encoder/tokenizer_config.json
79489a52be45e6fa033521e8ce8e4f62aedc0a742ee2aa6fc04667e5b0b1454d  models/MedCPT-Cross-Encoder/vocab.txt
217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14  models/llm/Qwen3.5-4B-Q4_K_M.gguf
```

## Image
`spark-pubmed:dev`, built 2026-12-26 from `main` at `ead78d5`: `sha256:9bea63982999f4cb7a103e84b371bad39d91635815a24fbef05ce43f0f4bebb8` (9,423,715,204 bytes). The 8 model hashes above were recomputed inside this image (`sha256sum` under `/app/models`) and all match.

The tarball hash, and hashes of the index and corpus manifests, are added when the 01-15 package is frozen.
