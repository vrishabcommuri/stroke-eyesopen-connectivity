import mne

import nlgc

import numpy as np
import os
import pathlib

import stroke_ec as experiment
import eelfarm
import itertools

import warnings

# warnings.filterwarnings('ignore')

import pickle

import eelbrain
import pathlib

kwargsEC1 = {'raw': 'tsss-beta-causal-EC1', 'parc': 'aparc', 'epoch': 'restingEC1'}


def find_lambda(subject, visit, session):
    for i in range(1): # 5 trials per subject, just do first one for now
        start_time = i*60
        end_time = (i+1)*60
        
        neig = 4
        dst = f"/Volumes/Expansion/strokedata/mbsr_ec/Results/beta/4eig2ord/[{subject}]-[neig={neig}]-[visit={visit}]-[session={session}]-[trial={i}]-[13-25Hz]-[fullmodel].pickle"

        if pathlib.Path(dst).is_file():
            print(f"{dst} exists; continuing")
            continue
        
        print(subject, visit, session, start_time, end_time)
        experiment.e.set(subject=subject, visit=visit, session=session)
        print("loading sources", i)
        src_target = experiment.e.load_src(src='ico-1')

        print("loading forward")

        forward = experiment.e.load_fwd(src='ico-4', ndvar=False)

        print("converting forward")
        forward = mne.convert_forward_solution(forward, force_fixed=True)
        print("forward loaded")

        # original sampling frequency = 1000 but with 10 decim now 100 (has to be greater than 2x40(highest frequency) but want it lower than 1000 as that is really short and unlikely to see links over that time given only 60 seconds (60/1000)
        ds = experiment.e.load_epochs(subject, decim=10, ndvar=False, reject=False)

        epochs = ds['epochs']
        evoked = epochs[0].average()

        # evoked = evoked.filter(1, 4, phase='minimum')
        # evoked = evoked.decimate(2, offset=1)  # 50 Hz
        evoked = evoked.resample(sfreq=50)
        evoked.crop(tmin=start_time, tmax=end_time)
        
        cov = experiment.e.load_cov(raw=f'tsss-beta-causal-EC1')
       

        print("epochs and cov loaded")

        # lam = [1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
        lam = [0.05, 0.063, 0.079, 0.1, 0.125, 0.158, 0.2]

        print("start NLGC")
        server.put(dst, nlgc.nlgc_map, subject, evoked, forward, cov, src_target, use_es=False,
                order=2, n_eigenmodes=neig, patch_idx=list(range(84)),
                lambda_range=lam, max_iter=500, max_cyclic_iter=3,
                tol=1e-5, sparsity_factor=0.0, var_thr=1.0, cv=5)


# +
if __name__ == "__main__":
    # this may change so if it doesn't work go to system settings -> network -> WiFi -> details -> TCP/IP -> IP Address
    # and paste the IP into the address field
    server = eelfarm.start_server(address="10.229.43.52")

#     eelbrain.gui.run(block=False)

    for session in experiment.RESTING:
        experiment.e.set(**kwargsEC1)

        if '6m' in session:
            visit = '6m'
            s = 'resting' + session[:-2]
        else:
            visit = ''
            s = 'resting' + session

        for sub in experiment.RESTING[session]:
            try:
                find_lambda(sub, visit, s)
            except Exception as e:
                print(sub, visit, session, " encountered an error ", e)
                continue

    print("finished")
