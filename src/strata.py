"""Pool strata from the knowledge labels -> data/strata.csv.

A person is in stratum U ("unfamiliar") if at least 3 of the 14 models are sure-unknown on at least one of the person's two
facts, otherwise in stratum R. The strata only steer sampling (half of each puzzle's people are drawn from U); they are not
an analysis variable.

Usage: python src/strata.py data/probe_labels.csv.gz data/people.csv data/strata.csv
"""
import sys
import numpy as np, pandas as pd

if __name__ == '__main__':
    LB = pd.read_csv(sys.argv[1]); pool = pd.read_csv(sys.argv[2])
    unk = LB[LB.label == 'unknown'].groupby('qid').model.nunique()
    U = set(unk[unk >= 3].index)
    st = pool[['qid']].assign(stratum=np.where(pool.qid.isin(U), 'U', 'R'))
    st.to_csv(sys.argv[3], index=False); print(st.stratum.value_counts().to_dict())
