"""Stage 0 dataset integrity, label mapping, feature exclusion, and schema tests."""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from backend.app.data.manifest import load_manifest, repo_root, verify_manifest
from backend.app.data.schema import (
    FORBIDDEN_IDENTIFIER_COLS,
    extract_cic_feature_columns,
    extract_unsw_feature_columns,
    load_common_features,
    load_label_map,
    map_label_strict,
    normalize_cic_header,
)
from backend.app.data.yaml_utils import load_yaml_file


class TestStage0Datasets(unittest.TestCase):
    """Verify raw manifest integrity, strict label maps, and common feature rules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = repo_root()
        cls.manifest = load_manifest(cls.root / "datasets" / "manifest_raw.json")
        cls.cic_map = load_label_map("cic_ids2017", cls.root)
        cls.unsw_map = load_label_map("unsw_nb15", cls.root)
        cls.common_spec = load_common_features(cls.root)

    def test_raw_manifest_hashes_and_readonly(self) -> None:
        """Fail if any raw file hash or size differs from datasets/manifest_raw.json."""
        verified = verify_manifest(root=self.root)
        self.assertEqual(len(verified), 11)
        for entry in verified:
            fpath = self.root / entry["path"]
            self.assertFalse(os.access(fpath, os.W_OK), f"Raw file is writable: {entry['path']}")

    def test_tampered_file_hash_fails_verification(self) -> None:
        """Verify manifest verification fails when a raw file hash differs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            raw_dir = tmp_root / "datasets" / "raw"
            raw_dir.mkdir(parents=True)
            sample = raw_dir / "sample.csv"
            sample.write_text("a,b\n1,2\n", encoding="utf-8")

            bad_manifest = tmp_root / "datasets" / "manifest_raw.json"
            bad_manifest.write_text(
                json.dumps(
                    {
                        "manifest_version": "1.0",
                        "files": [
                            {
                                "path": "datasets/raw/sample.csv",
                                "sha256": "0" * 64,
                                "size_bytes": sample.stat().st_size,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                verify_manifest(bad_manifest, tmp_root)

    def test_unmapped_label_raises_error(self) -> None:
        """Fail if any unmapped label is passed or appears in raw datasets."""
        with self.assertRaises(KeyError):
            map_label_strict("UNKNOWN_ATTACK_TYPE", self.cic_map)
        with self.assertRaises(KeyError):
            map_label_strict("Backdoors", self.unsw_map)

    def test_all_real_labels_are_mapped(self) -> None:
        """Scan every row of CIC-IDS2017 and UNSW-NB15 CSVs and assert 100% label coverage."""
        for entry in self.manifest["files"]:
            role = entry["role"]
            fpath = self.root / entry["path"]
            if role == "cic_ids2017":
                with fpath.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.reader(handle)
                    raw_hdr = next(reader)
                    cols, kept_idx, _ = normalize_cic_header(raw_hdr)
                    label_pos = kept_idx[cols.index("Label")]
                    for row in reader:
                        if not row or row == raw_hdr:
                            continue
                        map_label_strict(row[label_pos], self.cic_map)
            elif role in ("unsw_nb15_train", "unsw_nb15_test"):
                with fpath.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.reader(handle)
                    header = next(reader)
                    ac_pos = header.index("attack_cat")
                    for row in reader:
                        if not row or row == header:
                            continue
                        map_label_strict(row[ac_pos], self.unsw_map)

    def test_common_features_exist_in_both_datasets(self) -> None:
        """Fail if any common feature source column is missing from either dataset."""
        cic_entries = [e for e in self.manifest["files"] if e["role"] == "cic_ids2017"]
        unsw_entries = [e for e in self.manifest["files"] if e["role"] in ("unsw_nb15_train", "unsw_nb15_test")]

        cic_headers = []
        for entry in cic_entries:
            with (self.root / entry["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
                raw_hdr = next(csv.reader(handle))
                cols, _, _ = normalize_cic_header(raw_hdr)
                cic_headers.append(set(cols))

        unsw_headers = []
        for entry in unsw_entries:
            with (self.root / entry["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
                unsw_headers.append(set(next(csv.reader(handle))))

        self.assertTrue(len(self.common_spec["features"]) > 0)
        for feat in self.common_spec["features"]:
            cic_cols = set(feat["cic_ids2017"]["columns"])
            unsw_cols = set(feat["unsw_nb15"]["columns"])
            for hdr_set in cic_headers:
                self.assertTrue(
                    cic_cols.issubset(hdr_set),
                    f"CIC missing columns {cic_cols - hdr_set} for feature {feat['name']}",
                )
            for hdr_set in unsw_headers:
                self.assertTrue(
                    unsw_cols.issubset(hdr_set),
                    f"UNSW missing columns {unsw_cols - hdr_set} for feature {feat['name']}",
                )

    def test_unsw_id_and_attack_cat_excluded_from_features(self) -> None:
        """Confirm UNSW id, attack_cat, and label are excluded from model features."""
        for role in ("unsw_nb15_train", "unsw_nb15_test"):
            entry = next(e for e in self.manifest["files"] if e["role"] == role)
            with (self.root / entry["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
                header = next(csv.reader(handle))
            feats = extract_unsw_feature_columns(header)
            self.assertNotIn("id", feats)
            self.assertNotIn("attack_cat", feats)
            self.assertNotIn("label", feats)
            self.assertEqual(len(feats), 42)

    def test_ports_ips_timestamps_ids_excluded_from_common_space(self) -> None:
        """Confirm ports, IPs, timestamps, and IDs are excluded from common_features.yaml and CIC features."""
        forbidden = {
            "id",
            "srcip",
            "dstip",
            "sport",
            "dsport",
            "Destination Port",
            "Stime",
            "Ltime",
            "Label",
            "label",
            "attack_cat",
        }
        self.assertTrue(forbidden.issubset(FORBIDDEN_IDENTIFIER_COLS))
        for feat in self.common_spec["features"]:
            all_src = set(feat["cic_ids2017"]["columns"]) | set(feat["unsw_nb15"]["columns"])
            overlap = all_src & forbidden
            self.assertFalse(overlap, f"Forbidden columns {overlap} found in common feature {feat['name']}")

        # Also check CIC feature extraction excludes Destination Port and Label
        cic_entry = next(e for e in self.manifest["files"] if e["role"] == "cic_ids2017")
        with (self.root / cic_entry["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
            cols, _, _ = normalize_cic_header(next(csv.reader(handle)))
        cic_feats = extract_cic_feature_columns(cols)
        self.assertNotIn("Destination Port", cic_feats)
        self.assertNotIn("Label", cic_feats)
        self.assertEqual(len(cic_feats), 76)

    def test_family_map_references_only_canonical_labels(self) -> None:
        """Confirm family_map.yaml only uses canonical labels defined in cic2017_map and unsw_map."""
        family_doc = load_yaml_file(self.root / "backend" / "app" / "data" / "label_maps" / "family_map.yaml")
        cic_canon = set(self.cic_map.values())
        unsw_canon = set(self.unsw_map.values())

        seen_cic = set()
        seen_unsw = set()
        for fam_name, spec in family_doc["families"].items():
            for item in spec["cic_ids2017"]:
                self.assertIn(item["label"], cic_canon, f"Unknown CIC label in family {fam_name}")
                self.assertIn(item["equivalence"], ("exact", "approximate"))
                seen_cic.add(item["label"])
            for item in spec["unsw_nb15"]:
                self.assertIn(item["label"], unsw_canon, f"Unknown UNSW label in family {fam_name}")
                self.assertIn(item["equivalence"], ("exact", "approximate"))
                seen_unsw.add(item["label"])

        self.assertEqual(seen_cic, cic_canon)
        self.assertEqual(seen_unsw, unsw_canon)

    def test_combined_profile_matches_manifest_hashes(self) -> None:
        """Verify stage0_combined_profile.json references manifest_raw.json and matching SHA-256 hashes."""
        profile_path = self.root / "datasets" / "profiles" / "stage0_combined_profile.json"
        self.assertTrue(profile_path.is_file())
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        self.assertEqual(profile["manifest_ref"], "datasets/manifest_raw.json")
        manifest_hashes = {e["path"]: e["sha256"] for e in self.manifest["files"]}
        for ds in profile["datasets"].values():
            for src in ds["source_files"]:
                self.assertEqual(src["sha256"], manifest_hashes[src["path"]])


if __name__ == "__main__":
    unittest.main()
