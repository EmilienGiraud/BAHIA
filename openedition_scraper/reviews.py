from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
FILES_DIR = BASE_DIR / "files"


@dataclass(frozen=True)
class ReviewConfig:
    slug: str
    name: str
    base_url: str
    index_specs: dict[str, dict]

    @property
    def data_dir(self) -> Path:
        return FILES_DIR / self.slug

    @property
    def journal_urls_path(self) -> Path:
        return self.data_dir / "journals_urls.json"

    @property
    def journals_path(self) -> Path:
        return self.data_dir / "journals.json"

    @property
    def articles_path(self) -> Path:
        return self.data_dir / "articles.json"

    @property
    def authors_path(self) -> Path:
        return self.data_dir / "authors.json"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def dataset_dir(self) -> Path:
        return self.data_dir / "dataset"


REVIEW_CONFIGS = {
    "terrain": ReviewConfig(
        slug="terrain",
        name="Terrain. Anthropologie & sciences humaines",
        base_url="https://journals.openedition.org/terrain/",
        index_specs={
            "keyword": {"root_id": 10048, "skip_ids": {10048, 10049, 10053}},
            "theme": {"root_id": 10051, "skip_ids": {10051}},
            "place": {"root_id": 10052, "skip_ids": {10052}},
        },
    ),
    "cal": ReviewConfig(
        slug="cal",
        name="Cahiers des Amériques latines",
        base_url="https://journals.openedition.org/cal/",
        index_specs={
            "keyword": {"root_id": 49, "skip_ids": {49, 50, 56, 57}},
            "place": {"root_id": 51, "skip_ids": {51}},
        },
    ),
    "jsa": ReviewConfig(
        slug="jsa",
        name="Journal de la Société des américanistes",
        base_url="https://journals.openedition.org/jsa/",
        index_specs={
            "keyword": {"root_id": 10498, "skip_ids": {10498}},
            "place": {"root_id": 10500, "skip_ids": {10500}},
            "theme": {"root_id": 10502, "skip_ids": {10502}},
        },
    ),
}


def get_review_config(slug: str) -> ReviewConfig:
    try:
        return REVIEW_CONFIGS[slug]
    except KeyError as exc:
        known = ", ".join(sorted(REVIEW_CONFIGS))
        raise ValueError(f"Unknown review '{slug}'. Expected one of: {known}") from exc
