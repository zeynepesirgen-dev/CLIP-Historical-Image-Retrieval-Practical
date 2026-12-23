# Private input setup

The public `split_assignments.csv` and `queries.csv` are sufficient to inspect the evaluation design, not to execute historical training by themselves. The exact private manifest, photo bytes and captions must be obtained from the authorised original project. See EyCon project https://eycon.huma-num.fr/s/en/page/accueil and dataset documentation https://doi.org/10.5281/zenodo.11449122. No item-level source URL or licence was captured in the original local manifest, so exact accession-level acquisition remains unverified.

The original frozen manifest is at `MyDrive/YZM5110_Practical_Project/data/original/corrected_frozen_manifest.csv`. Its SHA-256 is in `manifest_checksum.txt`; the CSV includes image_id, image_path (Drive relative), caption, archive, split, primary_label, source_url, license, group_id, collection_id, caption_language, related_ids, pixel_sha256, caption_key, leakage_group, page_group, caption_original, corrected_group. It is intentionally not public. Do not commit this file.

If you have the private archived Stage 3 `metadata_cleaning_manifest.csv` from `final_results.zip` but lost the original manifest, you can recover its exact bytes:
```bash
python scripts/recover_private_manifest.py /path/to/metadata_cleaning_manifest.csv /private/path/corrected_frozen_manifest.csv
```
The script checks the recovered file against the recorded SHA-256 before writing. Keep both inputs and outputs private. Place the restored manifest at the Drive path above. If images have moved, use the notebook's IMAGE_ROOT option pointing to a flat folder with the exact image IDs and original pixels. Verify reproduction against the public split file and fixed query checksum; no test label changes.

Queries were manually formulated in French and are not exact catalogue copies; they can have more than one annotated positive. A broad or vague query may have unannotated relevant records. The test labels are fixed and must not be changed to improve the scores. Public release includes the student-authored annotations but not original catalogue data.
