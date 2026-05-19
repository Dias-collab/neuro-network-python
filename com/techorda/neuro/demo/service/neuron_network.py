import math
import random
from typing import List, Sequence


class NeuronNetwork:
    def __init__(self):
        random.seed(42)
        self.radius = 5.0
        self.hidden_size = 8
        self.learning_rate = 0.03
        self.training_history = []
        self.test_metrics = {}
        self.hidden_weights = [
            [random.uniform(-0.5, 0.5) for _ in range(3)]
            for _ in range(self.hidden_size)
        ]
        self.hidden_biases = [0.0 for _ in range(self.hidden_size)]
        self.output_weights = [random.uniform(-0.5, 0.5) for _ in range(self.hidden_size)]
        self.output_bias = 0.0

    def initialize_weights(self, layer):
        for neuron in layer.neurons:
            neuron.weights = [random.uniform(-0.5, 0.5) for _ in neuron.weights]
            neuron.bias = random.uniform(-0.5, 0.5)

    def _features(self, inputs: Sequence[float]) -> List[float]:
        if len(inputs) != 2:
            raise ValueError("Circle task expects two inputs: x and y")

        x, y = inputs
        return [
            x / self.radius,
            y / self.radius,
            (x * x + y * y) / (self.radius * self.radius),
        ]

    def _forward(self, features: Sequence[float]) -> tuple[List[float], float]:
        hidden_outputs = []

        for neuron_index in range(self.hidden_size):
            total = self.hidden_biases[neuron_index]
            for feature_index in range(len(features)):
                total += self.hidden_weights[neuron_index][feature_index] * features[feature_index]
            hidden_outputs.append(math.tanh(total))

        output_total = self.output_bias
        for neuron_index in range(self.hidden_size):
            output_total += self.output_weights[neuron_index] * hidden_outputs[neuron_index]

        return hidden_outputs, self._sigmoid(output_total)

    def predict(self, inputs: List[float]) -> List[float]:
        return [1.0 if self.predict_probability(inputs) >= 0.5 else 0.0]

    def predict_probability(self, inputs: List[float]) -> float:
        _, probability = self._forward(self._features(inputs))
        return probability

    def generate_data(self, count: int, seed: int = 1) -> tuple[List[List[float]], List[List[float]]]:
        random.seed(seed)
        training_inputs = []
        training_outputs = []

        for _ in range(count):
            x = random.uniform(-7.0, 7.0)
            y = random.uniform(-7.0, 7.0)
            training_inputs.append([x, y])
            training_outputs.append([self._circle_target(x, y)])

        for index in range(max(16, count // 20)):
            angle = 2.0 * math.pi * index / max(16, count // 20)
            x = self.radius * math.cos(angle)
            y = self.radius * math.sin(angle)
            training_inputs.append([x, y])
            training_outputs.append([1.0])

        return training_inputs, training_outputs

    def train(
        self,
        training_inputs: List[List[float]] | None = None,
        training_outputs: List[List[float]] | None = None,
        epochs: int = 50,
        learning_rate: float | None = None,
    ) -> None:
        generated_default_data = training_inputs is None or training_outputs is None

        if training_inputs is None or training_outputs is None:
            training_inputs, training_outputs = self.generate_data(5000)

        if learning_rate is None:
            learning_rate = self.learning_rate

        data = list(zip(training_inputs, training_outputs))
        self.training_history = []

        for epoch in range(epochs):
            random.shuffle(data)
            total_loss = 0.0
            correct = 0

            for inputs, expected in data:
                features = self._features(inputs)
                hidden_outputs, prediction = self._forward(features)
                target = expected[0]
                output_error = prediction - target
                old_output_weights = self.output_weights[:]
                total_loss += self._binary_cross_entropy(target, prediction)
                correct += int((prediction >= 0.5) == (target >= 0.5))

                for neuron_index in range(self.hidden_size):
                    gradient = output_error * hidden_outputs[neuron_index]
                    self.output_weights[neuron_index] -= learning_rate * gradient

                self.output_bias -= learning_rate * output_error

                for neuron_index in range(self.hidden_size):
                    hidden_error = output_error * old_output_weights[neuron_index]
                    tanh_derivative = 1.0 - hidden_outputs[neuron_index] ** 2
                    hidden_delta = hidden_error * tanh_derivative

                    for feature_index in range(len(features)):
                        gradient = hidden_delta * features[feature_index]
                        self.hidden_weights[neuron_index][feature_index] -= learning_rate * gradient

                    self.hidden_biases[neuron_index] -= learning_rate * hidden_delta

            self.training_history.append(
                {
                    "epoch": epoch + 1,
                    "loss": total_loss / len(data),
                    "accuracy": correct / len(data),
                }
            )

        if generated_default_data:
            test_inputs, test_outputs = self.generate_data(1000, seed=2)
            self.test_metrics = self.evaluate(test_inputs, test_outputs)
        else:
            self.test_metrics = self.evaluate(training_inputs, training_outputs)

    def evaluate(self, inputs: List[List[float]], outputs: List[List[float]]) -> dict:
        total_loss = 0.0
        correct = 0

        for input_vec, expected in zip(inputs, outputs):
            target = expected[0]
            probability = self.predict_probability(input_vec)
            total_loss += self._binary_cross_entropy(target, probability)
            correct += int((probability >= 0.5) == (target >= 0.5))

        return {
            "loss": total_loss / len(inputs),
            "accuracy": correct / len(inputs),
        }

    def _circle_target(self, x: float, y: float) -> float:
        return 1.0 if x * x + y * y <= self.radius * self.radius else 0.0

    def _binary_cross_entropy(self, target: float, prediction: float) -> float:
        epsilon = 1e-12
        prediction = min(max(prediction, epsilon), 1.0 - epsilon)
        return -(target * math.log(prediction) + (1.0 - target) * math.log(1.0 - prediction))

    def _sigmoid(self, value: float) -> float:
        if value >= 0:
            z = math.exp(-value)
            return 1.0 / (1.0 + z)

        z = math.exp(value)
        return z / (1.0 + z)
