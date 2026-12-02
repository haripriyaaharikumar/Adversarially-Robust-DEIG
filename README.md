# Adversarially-Robust-DEIG : Accepted paper in UAI 2026 Robust Bayesian Decision Making under Adversarial Uncertainty https://arxiv.org/pdf/2607.08590

Install the following Python libraries before running the code:

torch

torchvision

gpytorch

scikit-learn

numpy

matplotlib

pandas



Running the Code

1. Configure the experiment settings

    Modify the configuration parameters in config.py, such as:

        epsilon values (eps_adv)

        dimensions (dim)

        decisions (Ndec)

        adversarialdimensions (adv_dims)

2. Select the acquisition function

    Choose your desired acquisition function in:

        main_nonsmooth.py


3. Plotting Adversarial Robustness Metrics


    python plots_evalmetrics_adv_robs.py



If you find this work useful, please cite this work:

@inproceedings{harikumar2026robust,
  title={Robust Bayesian decision making under adversarial uncertainty},
  author={Harikumar, Haripriya and Katt, Sammie and Barlas, Yasir Zubayr and Kaski, Samuel},
  booktitle={Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence},
  pages={1983--2007},
  year={2026}
}

