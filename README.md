# stroke-eyesopen-connectivity
Functional connectivity analysis of minor stroke patients' magnetoencephalography. Connectomes are compared between eyes-open and eyes-closed resting state recordings.

```stroke_ec.py``` defines the preprocessing pipeline <br>
```beta_eelfarm_lambdasearch.py``` runs NLGC with lambda cross-validation

In order to run the above scripts, access to the raw data are needed, which can be obtained upon reasonable request: vrishab@umd.edu. These are not needed unless a complete reanalysis from raw data is required. The connectivity maps

```mbsr_ec_Jstatistics_beta.pickle```<br>
```mbsr_eo_Jstatistics_beta.pickle```

are the output of the above scripts and may be used for post-hoc analyis.

The statistial analysis is run via <br>

```eelfarm_multiprocess_bayes_eo_vs_ec_general.py```<br>

This is a computationally and memory-intensive script that generally requires several computers and ~10-20 GB of storage. These scripts set up the hierarchical models and output the statistical parameter effect maps that relate whole-brain NLGC connectivity to the eyes-closed indicator regressor. 
