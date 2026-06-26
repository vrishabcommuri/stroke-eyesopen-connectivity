"""
refer to https://github.com/christianbrodbeck/Eelbrain/blob/master/examples/mouse/mouse.py
"""

from eelbrain import *
from eelbrain.pipeline import *
import eelbrain as eel
import mne
import itertools
from os.path import join, isfile


subs = ['R2678',
 'R2680',
 'R2685',
 'R2688',
 'R2691',
 'R2692',
 'R2694',
 'R2695',
 'R2700',
 'R2715',
 'R2753',
 'R2791',
 'R2799',
 'R2804',
 'R2807',
 'R2809',
 'R2814',
 'R2817',
 'R2829',
 'R2838',
 'R2846',
 'R2849',
 'R2856',
 'R2874',
 'R2875',
 'R2884',
 'R2888',
 'R2903',
 'R2913']

# Resting data is not collected the same way for all subjects.
# List of subjects with each session of resting data
# resting data {session}{visit}

# I don't know the actual splits, so just divvy them up this way temporarily
dummycontrols = subs[:len(subs)//2]
dummypatients = subs[len(subs)//2:]

RESTING = {
    'EC1': subs,
    'EC16m': subs,
}

class StrokeExp(MneExperiment):

    sessions = ['restingEC1', 'emptyroom']
    groups = {
        'c': Group(dummycontrols),
        'p': Group(dummypatients),
    }
    defaults = {
        'cov': 'emptyroom'
    }

    visits = ['', '6m']

    variables = {
        'cond': GroupVar(['c', 'p'])  # control or patient
    }

    # Pre-processing pipeline: each entry in `raw` specifies one processing step. The first parameter
    # of each entry specifies the source (another processing step or 'raw' for raw input data).
    raw = {
        # # Maxwell filter as first step (taking input from raw data, 'raw')
        'tsss': RawMaxwell('raw', st_duration=10, ignore_ref=True, st_correlation=0.9, st_only=True, bad_condition='warning'),
        'tsss-1-45-causal': RawFilter('tsss', 1, 45, phase='minimum'),
        'tsss-1-45-causal-EC1-ica': RawICA('tsss-1-45-causal', 'restingEC1', n_components=0.99),
        'tsss-1-45-causal-EC1-ica-apply': RawApplyICA('tsss-1-45-causal', 'tsss-1-45-causal-EC1-ica'),
        'tsss-delta-causal-EC1': RawFilter('tsss-1-45-causal-EC1-ica-apply', 1, 4, phase='minimum'),
        'tsss-theta-causal-EC1': RawFilter('tsss-1-45-causal-EC1-ica-apply', 4, 8, phase='minimum'),
        'tsss-alpha-causal-EC1': RawFilter('tsss-1-45-causal-EC1-ica-apply', 8, 13, phase='minimum'),
        'tsss-beta-causal-EC1': RawFilter('tsss-1-45-causal-EC1-ica-apply', 13, 25, phase='minimum'),
    }

    epochs = {
        # A PrimaryEpoch definition extracts epochs directly from continuous data. The first argument
        # specifies the recording session from which to extract the data (here: 'CAT'). The second
        # argument specifies which events to extract the data from (here: all events at which the
        # 'stimulus' variable, defined above, has a value of either 'prime' or 'target').
        # 'EC1': PrimaryEpoch('EC1', tmin=0, tmax=300, samplingrate=100),
        'restingEC1': PrimaryEpoch('restingEC1', sel=None, tmin=0, tmax=70, samplingrate=100),
    }

    # def load_epochs_modifiedannot(self, subject, decim=10, ndvar=False, reject=False):
    #     new_event = np.array([[10, 0, 2049]]) 
    #     return mne.Epochs(raw, new_event, event_id={'BEGIN': 2049}, tmin=0, tmax=80, baseline=(0, 0))

root_dir = "/Volumes/Expansion/strokedata/mbsr_ec"

e = StrokeExp(root_dir)
