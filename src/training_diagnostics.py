from tensorboard.backend.event_processing import event_accumulator

def load_tensorboard_scalars(log_dir, scalars = ['training_loss', 'validation_loss']):
    # Load TensorBoard events
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()

    steps = []
    vals = []

    for s in scalars:
        item = ea.Scalars(s)
        step = [x.step for x in item]
        steps.append(step)
        val = [x.value for x in item]
        vals.append(val)
    
    return steps, vals