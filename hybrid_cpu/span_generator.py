import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from span_coverage import SpanCandidates as Base

class SpanCandidates(Base):
    def __call__(self,text):
        return sorted(super().__call__(text))
