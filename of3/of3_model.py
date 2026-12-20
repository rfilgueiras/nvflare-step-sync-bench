import os

from openfold3.core.config import config_utils
from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
from openfold3.entry_points.validator import TrainingExperimentConfig
from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom


class OF3ServerModel(OpenFold3AllAtom):
    def __init__(self, runner_yaml: str | None = None):
        if runner_yaml is None:
            local_yml = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runner.yml')
            if os.path.exists(local_yml):
                runner_yaml = local_yml
            else:
                runner_yaml = os.environ.get('OF3_RUNNER_YAML')
                if not runner_yaml:
                    raise FileNotFoundError(
                        f'runner.yml not found at {local_yml} and OF3_RUNNER_YAML is not set'
                    )
        expt = TrainingExperimentRunner(
            TrainingExperimentConfig.model_validate(config_utils.load_yaml(runner_yaml))
        )
        super().__init__(model_config=expt.model_config)
