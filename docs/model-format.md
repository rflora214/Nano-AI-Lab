# Models, files and browser storage

## Four sizes that mean different things

| Measurement | Includes |
|---|---|
| Trainable parameters | Distinct learned values still available to training |
| Parameter payload bytes | Packed values and any quantization scales counted by that format |
| Compact binary bytes | Encoded model structure, masks, sharing information and packed values |
| JSON artifact bytes | Readable model fields, decimal values, whitespace and included metadata |

None of these is the total application size, peak RAM, or the firmware size of a physical device.

The bundled Tiny model has **2 parameters**, an **8-byte Float32 value payload**, a **21-byte compact binary**, and a **3,162-byte pretty-printed JSON file with metadata**. Adding notes or training history can enlarge JSON without changing the network.

## JSON model, version 1

The format identifier is `nano-ai-lab/model`. [serialize.js](../src/nn/serialize.js) defines serialization and validation.

| Field | Purpose |
|---|---|
| `format`, `version` | Identify the format and its supported version |
| `architecture` | Input size and layer sizes, activations and bias settings |
| `architectureString` | Readable sizes, such as `2-1` |
| `featureMask` | Five booleans selecting the prepared game inputs |
| `params` | Parameter values in network layout order |
| `mask` | Optional pruning mask |
| `shared` | Optional map tying slots to representative values |
| `counts` | Reported total, trainable, nonzero, pruned and shared counts |
| `metadata` | Training configuration/history, source, lineage and other context |

Each layer stores weights by output neuron followed by biases. Float32 values survive JSON round trips losslessly. The deserializer constructs the network from the architecture and parameter data; unsupported versions or non-finite values are rejected.

The app's import/export controls use JSON. Check the model's training conditions before comparing it with another model. A different feature contract requires a deliberate format or model compatibility decision.

## Compact binary

[binary.js](../src/compress/binary.js) implements the compact encoder and decoder. Its layout includes an 8-byte header, 4 bytes per layer, optional pruning and sharing data, and values in the chosen storage format. Sharing can reduce the number of trainable values while adding an index cost per connection.

Example: export the bundled Tiny model as Float32 binary from the repository root.

```bash
node --input-type=module <<'JS'
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { deserializeModel } from './src/nn/serialize.js';
import { encodeBinary } from './src/compress/binary.js';
const { net } = deserializeModel(JSON.parse(await readFile('docs/evidence/tiny.json', 'utf8')));
const bytes = encodeBinary(net, 'float32');
await mkdir('exports', { recursive: true });
await writeFile('exports/tiny.bin', bytes);
console.log(bytes.length, 'bytes');
JS
```

A binary file needs compatible decoding, inference and input processing to do anything. The interface imports JSON, not these `.bin` artifacts.

## Quantization

Float16, INT8 and experimental INT4/INT2 reduce value precision. Counts remain unchanged. The encoder includes scales needed by the applicable format. Quantized models must be evaluated: changing precision can improve or worsen behaviour.

## Persistent browser records

IndexedDB database `nano-ai-lab`, version 1, contains `models`, `experiments` and `checkpoints`. Model records include ID, name, version, timestamp, source and serialized model. Experiment records retain their conditions and measured results. Checkpoints preserve training state for a deterministic resume.

LocalStorage separately holds interface preferences, form values, game settings and human best scores. Browser profiles and origins have separate storage. `localhost:8090` and `127.0.0.1:8088` will not share a repository automatically.

## Backup

The backup format identifier is `nano-ai-lab/backup`. Its `stores` object contains arrays for the three IndexedDB stores. Import validates record structure, then writes the records in one transaction. IDs that already exist are overwritten; other IDs remain. Download a backup before clearing browser data.

A full backup does not include localStorage preferences. An Experiment History archive also does not substitute for the full model backup. Use **Settings → Download full backup** when moving the complete lab.
