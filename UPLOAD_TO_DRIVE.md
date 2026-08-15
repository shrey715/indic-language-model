# Large Artifacts — Manual Google Drive Upload Checklist

These files/directories are gitignored (see `.gitignore`) and never pushed. Upload them
to the project's Google Drive folder yourself, then check them off here and drop the
folder link into `README.md`.

Update this list whenever a script produces a new large artifact.

- [ ] `hindi/data/raw/downloaded/*.txt` — raw Sangraha Hindi pull
- [ ] `nepali/data/raw/downloaded/*.txt` — raw Sangraha Nepali pull
- [ ] `hindi/data/raw/manual/*.jsonl` — manual-scrape Hindi corpus
- [ ] `nepali/data/raw/manual/*.jsonl` — manual-scrape Nepali corpus
- [ ] `hindi/data/processed/*/data.txt` — final Hindi train/val/test splits
- [ ] `nepali/data/processed/*/data.txt` — final Nepali train/val/test splits
- [ ] `scripts/cache/lid.176.bin` — fastText language-ID model (cached, not re-fetched)
- [ ] Wikipedia dumps (`hiwiki`/`newiki` `-latest-pages-articles.xml.bz2`)
- [ ] KenLM `*.arpa` / `*.binary` files (per language)

Not on this list (small enough to commit directly to git instead):
tokenizer `.model`/`.vocab` files, all `manifest.json`/`split_manifest.json`/`*_stats.json`.
