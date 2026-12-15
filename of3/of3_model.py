from openfold3.core.config import config_utils
from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
from openfold3.entry_points.validator import TrainingExperimentConfig
from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom


class OF3ServerModel(OpenFold3AllAtom):
    def __init__(self, runner_yaml: str = '/opt/data/of3_ops/runner.yml'):
        expt = TrainingExperimentRunner(
            TrainingExperimentConfig.model_validate(config_utils.load_yaml(runner_yaml))
        )
        super().__init__(model_config=expt.model_config)
