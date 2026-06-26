# +
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
import pickle
from scipy.stats import permutation_test
from functools import partial
import multiprocess
from multiprocess import Pool
from tqdm.notebook import tqdm
import pathlib
import openpyxl
from scipy.stats import bootstrap
import pytensor
import os
import eelfarm
import multiprocess_variational_bayes
import eelbrain as eel
import numpy as np
import mne
import bambi as bmb
import copy
import networkx as nx
from collections import deque

import networkx as nx
from scipy.spatial.distance import euclidean

from collections import deque


# +
def partition(mat):
    n, n = mat.shape
    n = n//2
    A = np.zeros((4, n, n))
    A[0] = mat[:n, :n]
    A[1] = mat[n:, n:]
    A[2] = mat[n:, :n]
    A[3] = mat[:n, n:]
    return A

def unpartition(mat):
    n, n = mat[0].shape
    A = np.zeros((n*2, n*2))
    A[:n, :n] = mat[0]
    A[n:, n:] = mat[1]
    A[n:, :n] = mat[2]
    A[:n, n:] = mat[3]
    return A

def reflect(mat):
    return mat[[1, 0, 3, 2], ...]

df_mbsr = pd.read_excel('./Mindfulness_deidentified.xlsx')
gr = df_mbsr.groupby('hemi').apply(lambda x: x['R number'])
rhsubs, lhsubs = gr[0].values.tolist(), gr[1].values.tolist()


# +
def create_balanced_transform(src, n_super_hemi):
    def build_graph(src_hemi):
        G = nx.Graph()
        tris = src_hemi['use_tris']
        for tri in tris:
            G.add_edge(tri[0], tri[1])
            G.add_edge(tri[1], tri[2])
            G.add_edge(tri[2], tri[0])
        return G

    def get_matching_priority(G):
        # use Edmonds' blossom algorithm to define preferred neighbors.
    
        matching = nx.algorithms.matching.max_weight_matching(
            G, maxcardinality=True
        )

        priority = {v: set() for v in G.nodes}
        for u, v in matching:
            priority[u].add(v)
            priority[v].add(u)

        return priority

    def balanced_labels(G, n_super):
        n_vertices = G.number_of_nodes()
        target_size = n_vertices // n_super

        unassigned = set(G.nodes)
        labels = np.full(n_vertices, -1, dtype=int)

        # blossom-derived priority
        priority_neighbors = get_matching_priority(G)

        cluster_id = 0

        while unassigned and cluster_id < n_super:
            start = min(unassigned)  # preserves deterministic ordering
            unassigned.remove(start)

            queue = deque([start])
            cluster = [start]

            while queue and len(cluster) < target_size:
                v = queue.popleft()

                # matched neighbors first
                neighbors = list(G.neighbors(v))

                matched = [n for n in neighbors if n in priority_neighbors[v]]
                unmatched = [n for n in neighbors if n not in priority_neighbors[v]]

                for group in (matched, unmatched):
                    for n in group:
                        if n in unassigned:
                            cluster.append(n)
                            queue.append(n)
                            unassigned.remove(n)

                        if len(cluster) >= target_size:
                            break
                    if len(cluster) >= target_size:
                        break

            for v in cluster:
                labels[v] = cluster_id

            cluster_id += 1

        # assign leftovers to last cluster
        for v in unassigned:
            labels[v] = cluster_id - 1

        return labels

    # process hemispheres 
    G_lh = build_graph(src[0])
    labels_lh = balanced_labels(G_lh, n_super_hemi)

    G_rh = build_graph(src[1])
    labels_rh = balanced_labels(G_rh, n_super_hemi)

    # offset rh labels
    labels = np.concatenate([labels_lh, labels_rh + n_super_hemi])

    n_super_total = n_super_hemi * 2
    n_vertices_total = len(labels)

    # build transformation matrix 
    T = np.zeros((n_super_total, n_vertices_total))
    for i in range(n_super_total):
        verts = np.where(labels == i)[0]
        if len(verts) > 0:
            T[i, verts] = 1.0 / len(verts)

    return T, labels


from scipy.spatial.distance import cdist

def make_smoothing_matrix(src, sigma=0.015, hemispherewise=True):
    """
    create a spatial smoothing matrix W for an MNE source space.

    parameters
    ----------
    src : list of dict
        The MNE source space (src[0] = L hemisphere, src[1] = R hemisphere).
    sigma : float
        Gaussian kernel standard deviation in meters (default 0.015 = 15 mm).
    hemispherewise : bool
        If True, smoothing is restricted to each hemisphere separately.

    returns
    -------
    W : ndarray, shape (n_vertices, n_vertices)
        The smoothing matrix. Apply to a connectivity matrix as:
            C_smooth = W @ C @ W.T
    """
    # get vertex coordinates for each hemisphere
    rr_lh = src[0]["rr"][src[0]["vertno"]]
    rr_rh = src[1]["rr"][src[1]["vertno"]]
    
    coords = np.vstack([rr_lh, rr_rh])  # shape (n_vertices, 3)
    n_vertices = coords.shape[0]

    # compute pairwise euclidean distances
    D = cdist(coords, coords)  # n_vertices x n_vertices

    # gaussian kernel
    W = np.exp(-(D ** 2) / (2 * sigma ** 2))

    if hemispherewise:
        n_lh = rr_lh.shape[0]
        n_rh = rr_rh.shape[0]
        W[:n_lh, n_lh:] = 0
        W[n_lh:, :n_lh] = 0

    # row-normalize
    W = W / W.sum(axis=1, keepdims=True)
    
    return W

def make_bartlett_smoothing_matrix(src, r_max=0.02, hemispherewise=True):
    """
    r_max : float
        The maximum distance for smoothing in meters (e.g., 0.02 = 20mm).
        Weights drop linearly to 0 at this distance.
    """
    rr_lh = src[0]["rr"][src[0]["vertno"]]
    rr_rh = src[1]["rr"][src[1]["vertno"]]
    coords = np.vstack([rr_lh, rr_rh])
    
    # pairwise distances
    D = cdist(coords, coords)

    # bartlett kernel: 1 - (d/r_max) for d < r_max, else 0
    W = np.maximum(0, 1 - (D / r_max))
    
    # apply hemisphere constraint
    if hemispherewise:
        n_lh = rr_lh.shape[0]
        W[:n_lh, n_lh:] = 0
        W[n_lh:, :n_lh] = 0

    # row-normalize: ensures we don't scale the connectivity values up/down
    W = W / W.sum(axis=1, keepdims=True)
    
    return W

# replace this with path to your local fsaverage bem folder
src_target = mne.read_source_spaces(f"/Volumes/Expansion/Linguistic_v2/mri/fsaverage/bem/fsaverage-ico-1-src.fif")

W = make_bartlett_smoothing_matrix(src_target, r_max=0.03, hemispherewise=False)
anat, labels = create_balanced_transform(src_target, n_super_hemi=21)
anat_morphs = {'fsaverage': W @ anat.T}


# -

def fill_missing_na(dff):
    gb = dff.groupby(["subject", "visit", "session"]).apply(lambda x: np.setdiff1d(list(range(1)), x['trial'].values.astype(int)))


    dff_temp = dff.copy()
    for idx, missing in zip(gb.index, gb.values):
        if len(missing) == 0:
            continue

        for missing_trial in missing:
            missing_sub = idx[0]
            missing_visit = idx[1]
            missing_sess = idx[2]

            df_row = pd.DataFrame([missing_sub, missing_visit, 
                                    missing_sess, missing_trial, 
                                    np.nan * np.ones((84, 84)),
                                    np.nan * np.ones((42, 42))]).T
            df_row.columns = ['subject', 'visit', 'session', 'trial', 'J', 'B']

            dff_temp = pd.concat([dff_temp, df_row])
        print(idx, missing)

    return dff_temp

df1 = eel.load.unpickle("mbsr_eo_Jstatistics_beta.pickle")
df2 = eel.load.unpickle("mbsr_ec_Jstatistics_beta.pickle")
df = df1 + df2

# +
dff = pd.DataFrame(df)
dff.columns = ['subject', 'visit', 'session', 'trial', 'J']

dff.insert(5, 'B', dff.apply(lambda x: anat_morphs['fsaverage'].T @ x['J']/x['J'].sum() @ anat_morphs['fsaverage'], axis=1))
dff.insert(6, 'total', dff.apply(lambda x: x['J'].sum(), axis=1))

dff = fill_missing_na(dff)
dff.insert(4, "eyesclosed", dff.session.isin(['restingEC1']))


# +
def data_scale_raw(dff):
    data_raw = np.stack(dff['B'].values)
    totals = np.stack(dff['total'].values)

    # scalar offset away from 0 for lognormal to improve sampling convergence
    # doesn't do anything for inference since mean is decoupled from variance
    boost = 10_000 

    data_count = np.nan_to_num(data_raw)
    data_count = data_raw * boost

    # index nan data
    usemask = (~np.isnan(data_raw).sum(axis=1).sum(axis=1).astype(bool)) & (totals > 25)

    total_counts = data_count[usemask].sum(axis=0)
    threshold = np.percentile(total_counts, 50)  # keep top 50%

    mask = total_counts > threshold
    valmask = mask & mask.T
    
    return data_count, valmask, usemask


def extract_single_link_data(data_count, dff, i, j, usemask, nonzero=True, eps=0.01):
    values = data_count[usemask]
    dff = dff.copy().loc[usemask]
        
    dfout = pd.DataFrame([values[:, i, j], dff.subject, dff.visit, dff.eyesclosed]).T
    dfout.columns = ["connectivity", "subject", "visit", "eyesclosed"]
    
    if nonzero:
        dfout = dfout[dfout.connectivity > eps]
    
    if ((dfout.connectivity < eps) & (dfout.connectivity > 0)).sum() > 0:
        print(f"imputing {((dfout.connectivity < eps) & (dfout.connectivity > 0)).sum()} connectivity values")
    dfout.loc[dfout.connectivity < eps, 'connectivity'] = 0 
        
    dfout = dfout.reset_index(drop=True)
    
    dfout["connectivity"] = dfout["connectivity"].astype(float)
    dfout["subject"] = (
        dfout["subject"]
        .astype("category")
        .cat.remove_unused_categories()
    )
    dfout["visit"] = (
        dfout["visit"]
        .astype("category")
        .cat.remove_unused_categories()
    )
    dfout["eyesclosed"] = (
        dfout["eyesclosed"]
        .astype("category")
        .cat.remove_unused_categories()
    )
    return dfout


# +
n_machines = 20
n_cores = 20
n_nulls = 200
null_blocksize = 200
n_blocks = n_nulls//null_blocksize
data_count, valmask, usemask = data_scale_raw(dff)

print(f"processing {np.count_nonzero(data_count[usemask].sum(axis=0) * valmask)} cells using {usemask.mean()*100:.0f}% of trials")

pairs = list(zip(*np.where(data_count[usemask].sum(axis=0) * valmask)))

# +
pairs = list(zip(*np.where(data_count[usemask].sum(axis=0) * valmask)))

# splits links into segments that define a chunk. chunks are
# appropriately sized to be farmed out to individual cores
splits = np.array_split(pairs, n_cores*n_machines) 


priors = {'zero': {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=3),
            "eyesclosed": bmb.Prior("Normal", mu=0, sigma=1),

            # distributional params
            "sigma": bmb.Prior("Exponential", lam=3),
            "subject|Intercept": bmb.Prior("Exponential", lam=4),
            },
          'nonzero': {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=3),
            "eyesclosed": bmb.Prior("Normal", mu=0, sigma=1),

            # distributional params
            "sigma": bmb.Prior("Exponential", lam=3),
            "subject|Intercept": bmb.Prior("Exponential", lam=4),
              },
          }

interventions = {
    "eyesclosed": [0.0],
}

chunks = []
for nullstartidx in range(0, n_nulls, null_blocksize):
    chunkdata = []
    for splitpairs in splits:
        for i1, j1 in splitpairs:
            # get positive values with enough support
            linkdata = extract_single_link_data(data_count, dff, i1, j1, usemask=usemask, eps=0.01, nonzero=False)
            chunkdata.append([[i1, j1,                            # link indices
                               copy.deepcopy(linkdata),           # connectivity + regressors dataframe
                               {'zero': "connectivity ~ eyesclosed + (1|subject)",
                                'nonzero': "connectivity ~ eyesclosed + (1|subject)"},
                               priors,                               # fixed priors for all models
                               interventions,                     # null model clamp
                               nullstartidx,                      
                               null_blocksize,
                               'posteriormeans']])
    chunks.extend(chunkdata)

# +
server = eelfarm.start_server("your_ip_address") # your ip address here

for midx in range((len(chunks)//n_cores) + 1):
    datastart = midx * n_cores 
    dataend = (midx + 1) * n_cores

    n_nonzero = 0 
    for c in chunks[datastart:dataend]:
        if len(c) > 0:
            n_nonzero += 1
    if n_nonzero > 0:
        # your output path here
        dst = f"your_output_path/machine_{midx}_chunkdata.pickle"
        print(f"starting job {dst}")
        try:
            server.put(dst, multiprocess_variational_bayes.counterfactual_run_general_worker, chunks[datastart:dataend])
        except Exception as e:
            print(e, "continuing")
            continue
