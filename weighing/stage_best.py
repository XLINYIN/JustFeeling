"""Per-stage rolling training-error selections, separate from evaluation scores."""
import math
import statistics


class StageBest:
    def __init__(self, saved=None):
        self.records = dict(saved or {})

    def observe(self, stage, errors, window, tolerance, *, batch_index=None):
        if len(errors) != window:
            return None
        values = list(errors)
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError('invalid best-checkpoint error window')
        mean = statistics.mean(values)
        previous = self.records.get(str(stage))
        if previous is not None and mean >= previous['mean_error']:
            return None
        record = {'curriculum_stage': int(stage), 'mean_error': mean,
                  'median_error': statistics.median(values), 'window_tasks': window,
                  'success_count': sum(x < tolerance for x in values),
                  'error_history': values, 'error_basis': 'reset_initial_mass',
                  'selection_basis': 'rolling_stochastic_training_tasks_not_independent_evaluation'}
        if batch_index is not None:
            record.update(curriculum_batch_index=batch_index, selection_basis='complete_stochastic_training_batch')
        self.records[str(stage)] = record
        return dict(record)
