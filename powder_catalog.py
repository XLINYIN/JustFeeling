"""Load the selected 0.6 mm AoR powder parameter groups.

The workbook is a source of simulator parameters.  AoR is used for domain
selection and stratified evaluation only; it is deliberately not returned as
an agent observation.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import random


@dataclass(frozen=True)
class PowderParams:
    candidate_key: str
    angle_deg: float
    nominal_diameter_mm: float
    particle_count: int
    density_kg_m3: float
    trimer_fraction: float
    static_friction: float
    dynamic_static_ratio: float
    dynamic_friction: float
    linear_damping: float
    angular_damping: float
    cohesion_bond_number: float
    rolling_resistance_coefficient: float
    seed: int
    source_shard: str
    # Optional fields carried by the newer endpoint JSONL manifest.  The
    # legacy workbook keeps using the defaults below.
    contact_surface_static_friction: float | None = None
    contact_surface_dynamic_friction: float | None = None
    shape_seed: int | None = None
    shape: str = "sphere_trimer_mix"
    lobe_radius_scale: float = 0.85
    lobe_center_separation_scale: float = 0.80
    spacing_scale: float = 3.20
    initial_jitter_radius_fraction: float = 0.04
    restitution: float = 0.0
    numerical_mass_scale: float = 5.0

    @property
    def particle_radius_m(self) -> float:
        return 0.5e-3 * self.nominal_diameter_mm

    def to_env_overrides(self) -> dict[str, Any]:
        """Fields understood by ``PowderCfg`` in the clean Isaac environment."""
        if self.contact_surface_static_friction is None or self.contact_surface_dynamic_friction is None or self.shape_seed is None:
            raise ValueError("pairfriction training requires both spoon friction coefficients and shape_seed")
        return {
            "contact_surface_static_friction": self.contact_surface_static_friction,
            "contact_surface_dynamic_friction": self.contact_surface_dynamic_friction,
            "shape_seed": self.shape_seed,
            "particle_radius": self.particle_radius_m,
            "particle_count": self.particle_count,
            "density": self.density_kg_m3,
            "numerical_mass_scale": self.numerical_mass_scale,
            "shape": self.shape,
            "trimer_fraction": self.trimer_fraction,
            "lobe_radius_scale": self.lobe_radius_scale,
            "lobe_center_separation_scale": self.lobe_center_separation_scale,
            "spacing_scale": self.spacing_scale,
            "initial_jitter_radius_fraction": self.initial_jitter_radius_fraction,
            "static_friction": self.static_friction,
            "dynamic_friction": self.dynamic_friction,
            "restitution": self.restitution,
            "linear_damping": self.linear_damping,
            "angular_damping": self.angular_damping,
            "cohesion_bond_number": self.cohesion_bond_number,
            "rolling_resistance_coefficient": self.rolling_resistance_coefficient,
            "seed": self.seed,
        }


_REQUIRED = {
    "candidate_key", "angle_deg", "size_preset", "nominal_diameter_mm",
    "particle_count", "density_kg_m3", "trimer_fraction", "static_friction",
    "dynamic_static_ratio", "dynamic_friction", "linear_damping",
    "angular_damping", "cohesion_bond_number", "rolling_resistance_coefficient",
    "seed", "source_shard",
}


def _rows_from_xlsx(path: Path) -> Iterable[dict[str, Any]]:
    try:
        import openpyxl
    except ImportError:  # Isaac containers often omit openpyxl.
        yield from _rows_from_xlsx_stdlib(path)
        return
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if "Training Data" not in workbook.sheetnames:
        raise ValueError(f"{path} does not contain the 'Training Data' sheet")
    sheet = workbook["Training Data"]
    rows = sheet.iter_rows(values_only=True)
    headers = tuple(next(rows))
    missing = _REQUIRED.difference(headers)
    if missing:
        raise ValueError(f"Catalog is missing columns: {sorted(missing)}")
    for values in rows:
        if not values or values[0] is None:
            continue
        yield dict(zip(headers, values))


def _rows_from_xlsx_stdlib(path: Path) -> Iterable[dict[str, Any]]:
    """Minimal XLSX reader for the flat source workbook, with no dependencies."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in item.iter("{*}t")))
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_map = {item.attrib["Id"]: item.attrib["Target"] for item in rels}
        target = None
        for sheet in workbook.findall("m:sheets/m:sheet", ns):
            if sheet.attrib.get("name") == "Training Data":
                target = rel_map[sheet.attrib[f"{{{ns['r']}}}id"]]
                break
        if target is None:
            raise ValueError(f"{path} does not contain the 'Training Data' sheet")
        clean_target = target.lstrip("/")
        sheet_path = clean_target if clean_target.startswith("xl/") else "xl/" + clean_target
        root = ET.fromstring(archive.read(sheet_path))
        rows: list[list[Any]] = []
        for row in root.findall("m:sheetData/m:row", ns):
            values: list[Any] = []
            for cell in row.findall("m:c", ns):
                ref = cell.attrib.get("r", "A1")
                match = re.match(r"([A-Z]+)", ref)
                column = 0
                for char in match.group(1):
                    column = column * 26 + ord(char) - 64
                while len(values) < column:
                    values.append(None)
                raw = cell.find("m:v", ns)
                value: Any = None if raw is None else raw.text
                if cell.attrib.get("t") == "s" and value is not None:
                    value = shared[int(value)]
                elif cell.attrib.get("t") == "b":
                    value = value == "1"
                elif value is not None:
                    try:
                        value = float(value) if "." in value or "E" in value.upper() else int(value)
                    except ValueError:
                        pass
                values[column - 1] = value
            rows.append(values)
    headers = tuple(rows[0])
    missing = _REQUIRED.difference(headers)
    if missing:
        raise ValueError(f"Catalog is missing columns: {sorted(missing)}")
    for values in rows[1:]:
        if values and values[0] is not None:
            yield dict(zip(headers, values))


def _rows_from_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Read the endpoint powder manifest used by the 15--50 degree run."""
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path} line {line_number}") from exc
            overrides = record.get("parameter_overrides")
            if not isinstance(overrides, dict):
                raise ValueError(
                    f"{path} line {line_number} has no parameter_overrides object"
                )
            # Keep the manifest's native names and add the fields needed by
            # the common PowderParams constructor.
            row = dict(overrides)
            row.update({
                "candidate_key": record.get("powder_id", ""),
                "angle_deg": record.get("aor_deg"),
                "nominal_diameter_mm": float(overrides["particle_radius"]) * 2000.0,
                "density_kg_m3": overrides.get("density"),
                "dynamic_static_ratio": (
                    float(overrides["dynamic_friction"])
                    / max(float(overrides["static_friction"]), 1.0e-12)
                ),
                "seed": record.get("seed", record.get("simulation_seed", 20260923)),
                "source_shard": record.get("source", "endpoint_manifest"),
                "size_preset": (
                    "d0p3mm" if float(overrides["particle_radius"]) <= 0.0002
                    else "d0p6mm"
                ),
            })
            yield row


def _row_to_powder(row: dict[str, Any]) -> PowderParams:
    """Convert either a workbook row or an endpoint-manifest row."""
    return PowderParams(
        contact_surface_static_friction=float(row["contact_surface_static_friction"]),
        contact_surface_dynamic_friction=float(row["contact_surface_dynamic_friction"]),
        shape_seed=int(row["shape_seed"]),
        candidate_key=str(row["candidate_key"]),
        angle_deg=float(row["angle_deg"]),
        nominal_diameter_mm=float(row["nominal_diameter_mm"]),
        particle_count=int(row["particle_count"]),
        density_kg_m3=float(row.get("density_kg_m3", row.get("density"))),
        trimer_fraction=float(row["trimer_fraction"]),
        static_friction=float(row["static_friction"]),
        dynamic_static_ratio=float(row.get("dynamic_static_ratio", 0.0)),
        dynamic_friction=float(row["dynamic_friction"]),
        linear_damping=float(row["linear_damping"]),
        angular_damping=float(row["angular_damping"]),
        cohesion_bond_number=float(row["cohesion_bond_number"]),
        rolling_resistance_coefficient=float(row["rolling_resistance_coefficient"]),
        seed=int(row.get("seed", 20260923)),
        source_shard=str(row.get("source_shard", "catalog")),
        shape=str(row.get("shape", "sphere_trimer_mix")),
        lobe_radius_scale=float(row.get("lobe_radius_scale", 0.85)),
        lobe_center_separation_scale=float(row.get("lobe_center_separation_scale", 0.80)),
        spacing_scale=float(row.get("spacing_scale", 3.20)),
        initial_jitter_radius_fraction=float(row.get("initial_jitter_radius_fraction", 0.04)),
        restitution=float(row.get("restitution", 0.0)),
        numerical_mass_scale=float(row.get("numerical_mass_scale", 5.0)),
    )


def load_catalog(
    path: str | Path,
    *,
    min_aor_deg: float = 15.0,
    max_aor_deg: float = 50.0,
    size_preset: str = "d0p3mm",
) -> list[PowderParams]:
    """Return the rows selected by the supplied workbook's AoR rule."""
    result: list[PowderParams] = []
    source_path = Path(path)
    rows = _rows_from_jsonl(source_path) if source_path.suffix.lower() in {".json", ".jsonl"} else _rows_from_xlsx(source_path)
    for row in rows:
        if row["size_preset"] != size_preset:
            continue
        angle = float(row["angle_deg"])
        if not (min_aor_deg <= angle <= max_aor_deg):
            continue
        result.append(_row_to_powder(row))
    if not result:
        raise ValueError("No powder rows match the requested preset and AoR range")
    return result


def stratified_select_catalog(
    catalog: list[PowderParams],
    count: int,
    *,
    min_aor_deg: float = 15.0,
    max_aor_deg: float = 50.0,
    seed: int = 20260922,
) -> list[PowderParams]:
    """Select representative rows across four equal AoR bins."""
    if count <= 0:
        raise ValueError("count must be positive")
    if not catalog:
        raise ValueError("catalog must not be empty")
    if count >= len(catalog):
        return list(catalog)
    edges = [min_aor_deg + (max_aor_deg - min_aor_deg) * i / 4.0 for i in range(5)]
    bins: list[list[PowderParams]] = [[] for _ in range(4)]
    for row in catalog:
        index = min(3, max(0, int((row.angle_deg - min_aor_deg) / (max_aor_deg - min_aor_deg) * 4.0)))
        if edges[index] <= row.angle_deg <= edges[index + 1]:
            bins[index].append(row)
    rng = random.Random(seed)
    for group in bins:
        rng.shuffle(group)
    quotas = [count // 4] * 4
    for index in range(count % 4):
        quotas[index] += 1
    selected: list[PowderParams] = []
    for round_index in range(max(quotas)):
        for bin_index, quota in enumerate(quotas):
            if round_index < quota:
                selected.append(bins[bin_index][round_index % len(bins[bin_index])])
    return selected[:count]


def write_manifest(catalog: list[PowderParams], output: str | Path) -> None:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for item in catalog:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-aor", type=float, default=15.0)
    parser.add_argument("--max-aor", type=float, default=35.0)
    args = parser.parse_args()
    catalog = load_catalog(args.catalog, min_aor_deg=args.min_aor, max_aor_deg=args.max_aor)
    write_manifest(catalog, args.output)
    print(json.dumps({"rows": len(catalog), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
