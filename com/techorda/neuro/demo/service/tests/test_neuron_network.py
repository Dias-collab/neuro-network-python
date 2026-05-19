# python
import math
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from neuron_network import NeuronNetwork

def test_predict_returns_finite_output():
    network = NeuronNetwork()
    input_vec = [0.5, -0.2]
    output = network.predict(input_vec)
    assert len(output) == 1
    assert math.isfinite(output[0])

def test_train_improves_prediction():
    network = NeuronNetwork()
    inputs = [
        [0.0, 0.0],
        [1.0, 1.0]
    ]
    # baseline prediction for the target sample
    before = network.predict(inputs[1])
    network.train()  # uses default toy dataset if implemented like the provided example
    after = network.predict(inputs[1])
    assert abs(after[0] - 1.0) < abs(before[0] - 1.0)

def test_circle_predictions_after_training():
    network = NeuronNetwork()
    network.train()

    assert network.predict([0.0, 0.0]) == [1.0]
    assert network.predict([3.0, 4.0]) == [1.0]
    assert network.predict([5.0, 0.0]) == [1.0]
    assert network.predict([6.0, 0.0]) == [0.0]

def test_training_reports_loss_and_accuracy():
    network = NeuronNetwork()
    network.train()

    assert network.training_history
    assert network.training_history[-1]["loss"] >= 0.0
    assert 0.0 <= network.training_history[-1]["accuracy"] <= 1.0
    assert network.test_metrics["loss"] >= 0.0
    assert network.test_metrics["accuracy"] >= 0.95
