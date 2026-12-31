# PlantVillage RGB dataset

Source [Mohanty et al., PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage/tree/9e97599868962bd0079b8db4b7f1efa9185fa1e7) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Retain attribution and license when redistributing adapted data. The repository does not distribute training photographs.

The downloader verifies the pinned archive, two official split lists and leaf map against SHA-256 digests. It extracts only raw/color. The original local 15-class copy is excluded entirely.

The split lists contain 54,305 photos. All decoded, with 21 duplicate entries excluded. The audit compares content hashes and decoded pixels. It joins identical difference hashes with available leaf IDs and quarantines training groups sharing a test group. Ten more training images were excluded. No matching class-specific leaf ID was found for 13,815 images. Hash matching cannot detect every related view.

| Partition | Images | Classes |
| --- | ---: | ---: |
| Train | 36,943 | 38 |
| Validation | 6,624 | 38 |
| Test | 10,707 | 38 |

Validation uses approximately 15% of the remaining source training records grouped by leaf and class, with seed 42. Test records remain separate. Inspect artifacts/manifests for audit, invalid, excluded, overlap and split CSVs. Run the CLI commands download, audit, prepare, split and eda in that order before a new experiment.
