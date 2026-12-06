# models

One folder per model. The **card** (`card.yaml`) is tracked in git; the weights are not.

The card pins where the weights come from (repository and exact revision), their SHA-256,
licence, input format and labels. The backend loads weights only through the registry
(`docuvision.inference.registry`), which refuses a file whose checksum does not match.

Download every model listed here:

```bash
cd backend
uv run python -m docuvision.inference.fetch
```

| Model | Used for | Source | Licence |
|---|---|---|---|
| `doc-orientation` | Page orientation (0/90/180/270) before OCR | PaddlePaddle PP-LCNet_x1_0_doc_ori (ONNX) | Apache-2.0 |

Models we train ourselves (layout, script identification, handwriting) are added in their
phases with metrics measured on our evaluation sets.
