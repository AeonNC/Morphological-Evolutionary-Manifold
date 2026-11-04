# Standard Operating Procedures
Detailed steps for common MEM tasks.

## SOP-01: Adding a New Dataset
1. Create `data/raw/<dataset>/SOURCE_METADATA.json`.
2. Run `python -m mem.cli validate-provenance`.
3. Run `python -m mem.cli privacy-scan`.
4. Add records to `master_manifest.parquet`.
5. Run `python -m mem.cli audit-data`.
