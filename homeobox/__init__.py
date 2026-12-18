import homeobox.builtins  # noqa: F401  # register built-in specs
import homeobox.codecs  # noqa: F401  # register bitpacking codec
from homeobox._version import __version__
from homeobox.atlas import RaggedAtlas, create_or_open_atlas
from homeobox.batch_types import (
    DenseFeatureBatch,
    MultimodalBatch,
    SparseBatch,
    SparseSetBatch,
    SpatialTileBatch,
)
from homeobox.containers import (
    AnnDataContainer,
    DataContainer,
    FragmentsContainer,
    MultimodalContainer,
    SpatialBatchContainer,
)
from homeobox.dataloader import (
    MultimodalHoxDataset,
    UnimodalHoxDataset,
    make_loader,
)
from homeobox.fragments.genome_query import GenomeSortedReader, RegionResult
from homeobox.fragments.peak_matrix import FragmentCounter, GenomicRange
from homeobox.fragments.reconstruction import FragmentResult, IntervalReconstructor
from homeobox.ingestion import add_csc, add_from_anndata
from homeobox.multimodal import MultimodalResult
from homeobox.pointer_types import (
    DenseZarrPointer,
    SparseZarrPointer,
)
from homeobox.query import AtlasQuery
from homeobox.schema import (
    DatasetSchema,
    FeatureBaseSchema,
    HoxBaseSchema,
    OntologyAlignedField,
    PointerField,
    PolymorphicRegistryKeyField,
    RegistryKeyField,
    RegistrySpec,
    StableUIDBaseSchema,
    StableUIDField,
    combine_markers,
    default_registry_table_name,
)

__all__ = [
    "__version__",
    "RaggedAtlas",
    "create_or_open_atlas",
    "AtlasQuery",
    "DataContainer",
    "AnnDataContainer",
    "MultimodalContainer",
    "FragmentsContainer",
    "SpatialBatchContainer",
    "UnimodalHoxDataset",
    "MultimodalHoxDataset",
    "SparseBatch",
    "SparseSetBatch",
    "DenseFeatureBatch",
    "SpatialTileBatch",
    "MultimodalBatch",
    "make_loader",
    "add_from_anndata",
    "add_csc",
    "HoxBaseSchema",
    "FeatureBaseSchema",
    "DatasetSchema",
    "RegistryKeyField",
    "PolymorphicRegistryKeyField",
    "RegistrySpec",
    "OntologyAlignedField",
    "PointerField",
    "StableUIDBaseSchema",
    "StableUIDField",
    "combine_markers",
    "default_registry_table_name",
    "SparseZarrPointer",
    "DenseZarrPointer",
    "FragmentResult",
    "IntervalReconstructor",
    "FragmentCounter",
    "GenomicRange",
    "GenomeSortedReader",
    "RegionResult",
    "MultimodalResult",
]
