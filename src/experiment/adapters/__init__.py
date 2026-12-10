"""Method adapters: reduce each method's native output to a ``Decision``."""
from src.experiment.adapters.equiceval_adapter import EquiCEvalAdapter
from src.experiment.adapters.equivamap_adapter import EquivaMapAdapter
from src.experiment.adapters.equivamap_wl_adapter import EquivaMapWLAdapter
from src.experiment.adapters.naive_containment_adapter import NaiveContainmentAdapter
from src.experiment.adapters.ra_adapter import RAAdapter

__all__ = [
    "EquiCEvalAdapter",
    "EquivaMapAdapter",
    "EquivaMapWLAdapter",
    "NaiveContainmentAdapter",
    "RAAdapter",
]
