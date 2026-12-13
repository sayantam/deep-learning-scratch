import numbers
from collections import deque
from copy import deepcopy
from math import prod

import numpy as np
from numpy import ndarray
from scipy.special import logsumexp

from dls.dnn import Loss
from dls.dnn_ext import batch_softmax
from dls.foundations import assert_same_shape, dtanh, sigmoid, tanh


class NumberWithGrad:
    """A scalar and its dependencies in a small automatic differentiation graph."""

    def __init__(
        self,
        num: numbers.Real,
        depends_on: list["NumberWithGrad"] | None = None,
        creation_op: str = "",
    ) -> None:
        """Store a scalar and its dependencies.

        :param num: Scalar value to track.
        :param depends_on: Values used to produce this number, if any.
        :param creation_op: Operation that produced this number, such as add or mul.
        """
        self.num = num
        self.depends_on = depends_on or []
        self.creation_op = creation_op
        self.grad: numbers.Real | None = None

    def __add__(self, other: "numbers.Real | NumberWithGrad") -> "NumberWithGrad":
        """Add a scalar or another tracked number.

        :param other: Value to add.
        :returns: A tracked number containing the sum.
        """
        other_num_with_grad = self.ensure_number(other)
        return NumberWithGrad(
            self.num + other_num_with_grad.num,
            depends_on=[self, other_num_with_grad],
            creation_op="add",
        )

    def __mul__(self, other: "numbers.Real | NumberWithGrad") -> "NumberWithGrad":
        """Multiply by a scalar or another tracked number.

        :param other: Value to multiply by.
        :returns: A tracked number containing the product.
        """
        other_num_with_grad = self.ensure_number(other)
        return NumberWithGrad(
            self.num * other_num_with_grad.num,
            depends_on=[self, other_num_with_grad],
            creation_op="mul",
        )

    def backward(self, backward_grad: numbers.Real | None = None) -> None:
        """Accumulate and propagate a gradient through the graph.

        :param backward_grad: Incoming gradient; defaults to 1.0.
        """
        incoming = 1.0 if backward_grad is None else backward_grad
        if self.grad is None:
            self.grad = incoming
        else:
            self.grad += incoming

        if self.creation_op == "add":
            # send back on all previous operations
            for d in self.depends_on:
                d.backward(incoming)

        if self.creation_op == "mul":
            # For multiplication, each dependency receives the incoming gradient multiplied by every other dependency’s
            # value. If:
            # z = x₀ x₁ ⋯ xₙ₋₁,
            # then
            # ∂ z
            # ──── = ∏_{j ≠ i} xⱼ.
            # ∂ xᵢ
            for i, d in enumerate(self.depends_on):
                prod_xj = prod((o.num for j, o in enumerate(self.depends_on) if j != i))
                d.backward(prod_xj * incoming)

    @classmethod
    def ensure_number(cls, num: "numbers.Real | NumberWithGrad") -> "NumberWithGrad":
        """Wrap an untracked scalar or return a tracked number.

        :param num: Scalar or tracked number to convert.
        :returns: A NumberWithGrad instance.
        """
        if isinstance(num, cls):
            return num
        return NumberWithGrad(num)


class RNNNode:
    """A vanilla RNN computation for one time step of a batch."""

    def __init__(self) -> None:
        """Initialize the forward-pass cache, populated by :meth:`forward`."""
        self.X_out: ndarray | None = None
        self.H_out: ndarray | None = None
        self.H_int: ndarray | None = None
        self.Z: ndarray | None = None
        self.H_in: ndarray | None = None
        self.X_in: ndarray | None = None

    def forward(
        self, x_in: ndarray, H_in: ndarray, params_dict: dict[str, dict[str, ndarray]]
    ) -> tuple[ndarray, ndarray]:
        """Run one recurrent time step.

        :param x_in: Input array of shape (batch, input_size).
        :param H_in: Previous hidden state of shape (batch, hidden_size).
        :param params_dict: Parameter values and accumulated derivatives.
        :returns: Output scores and hidden state for the batch.
        """
        self.X_in = x_in
        self.H_in = H_in
        # concatenate the input and hidden state
        self.Z = np.column_stack((self.X_in, self.H_in))
        # updated hidden state
        self.H_int = (
            np.dot(self.Z, params_dict["W_f"]["value"]) + params_dict["B_f"]["value"]
        )
        self.H_out = tanh(self.H_int)
        self.X_out = (
            np.dot(self.H_out, params_dict["W_v"]["value"])
            + params_dict["B_v"]["value"]
        )
        return self.X_out, self.H_out

    def backward(
        self,
        X_out_grad: ndarray,
        H_out_grad: ndarray,
        params_dict: dict[str, dict[str, ndarray]],
    ) -> tuple[ndarray, ndarray]:
        """Accumulate parameter gradients for one time step.

        :param X_out_grad: Gradient of the output scores.
        :param H_out_grad: Gradient of the outgoing hidden state.
        :param params_dict: Parameter values and derivatives to accumulate into.
        :returns: Gradients of the input and previous hidden state.
        """
        assert_same_shape(X_out_grad, self.X_out)
        assert_same_shape(H_out_grad, self.H_out)
        params_dict["W_v"]["deriv"] += np.dot(self.H_out.T, X_out_grad)
        params_dict["B_v"]["deriv"] += X_out_grad.sum(axis=0)
        dh = np.dot(X_out_grad, params_dict["W_v"]["value"].T)
        dh += H_out_grad
        dH_int = dh * dtanh(self.H_int)
        params_dict["W_f"]["deriv"] += np.dot(self.Z.T, dH_int)
        params_dict["B_f"]["deriv"] += dH_int.sum(axis=0)
        dz = np.dot(dH_int, params_dict["W_f"]["value"].T)
        X_in_grad = dz[:, : self.X_in.shape[1]]
        H_in_grad = dz[:, self.X_in.shape[1] :]
        assert_same_shape(X_out_grad, self.X_out)
        assert_same_shape(H_out_grad, self.H_out)
        return X_in_grad, H_in_grad


class RNNLayer:
    """A vanilla recurrent layer with shared parameters across sequence steps."""

    def __init__(
        self, hidden_size: int, output_size: int, weight_scale: float | None = None
    ) -> None:
        """Configure a recurrent layer.

        :param hidden_size: Number of hidden-state features.
        :param output_size: Number of output features at each time step.
        :param weight_scale: Normal initialization standard deviation; if None, use fan-in scaling for weights and zero biases.
        """
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.weight_scale = weight_scale
        self.start_H: ndarray = np.zeros((1, hidden_size))
        self.first: bool = True
        self.cells: list[RNNNode | LSTMNode | GRUNode] = []
        self.vocab_size: int = 0
        self.params: dict[str, dict[str, ndarray]] = {}
        self.sequence_length: int | None = None

    def _init_params(self, inputs: ndarray) -> None:
        self.cells = [RNNNode() for _ in range(inputs.shape[1])]
        self.vocab_size = inputs.shape[2]
        self._initialize_parameters(
            {
                "W_f": (self.hidden_size + self.vocab_size, self.hidden_size),
                "B_f": (1, self.hidden_size),
                "W_v": (self.hidden_size, self.output_size),
                "B_v": (1, self.output_size),
            }
        )

    def _initialize_parameters(self, shapes: dict[str, tuple[int, int]]) -> None:
        self.params = {key: {} for key in shapes}
        for key, normal_size in shapes.items():
            if self.weight_scale is None and key.startswith("B_"):
                self.params[key]["value"] = np.zeros(normal_size)
            else:
                scale = self.weight_scale
                if scale is None:
                    scale = np.sqrt(1.0 / normal_size[0])
                self.params[key]["value"] = np.random.normal(
                    loc=0.0, scale=scale, size=normal_size
                )
            self.params[key]["deriv"] = np.zeros_like(self.params[key]["value"])

    def reset_hidden_state(self) -> None:
        """Reset the hidden state used to start the next sequence batch."""
        self.start_H = np.zeros((1, self.hidden_size))

    def clear_gradients(self) -> None:
        """Clear all accumulated parameter gradients."""
        for key in self.params:
            self.params[key]["deriv"] = np.zeros_like(self.params[key]["deriv"])

    def forward(self, x_seq_in: ndarray) -> ndarray:
        """Run the recurrent layer over a sequence batch.

        The final hidden states are averaged to initialize the next batch.

        :param x_seq_in: Input of shape (batch, sequence, input_size).
        :returns: Scores of shape (batch, sequence, output_size).
        """
        if self.first:
            self._init_params(x_seq_in)
            self.first = False
        batch_size = x_seq_in.shape[0]
        H_in = np.repeat(np.copy(self.start_H), batch_size, axis=0)
        seq_length = x_seq_in.shape[1]
        x_seq_out = np.zeros((batch_size, seq_length, self.output_size))
        for t in range(seq_length):
            x_in = x_seq_in[:, t, :]
            y_out, H_in = self.cells[t].forward(x_in, H_in, self.params)
            x_seq_out[:, t, :] = y_out
        self.start_H = H_in.mean(axis=0, keepdims=True)
        return x_seq_out

    def backward(self, x_seq_out_grad: ndarray) -> ndarray:
        """Backpropagate through the preceding forward pass.

        :param x_seq_out_grad: Output gradient of shape (batch, sequence, output_size).
        :returns: Input gradient of shape (batch, sequence, input_size).
        """
        batch_size = x_seq_out_grad.shape[0]
        h_in_grad = np.zeros((batch_size, self.hidden_size))
        seq_length = x_seq_out_grad.shape[1]
        x_seq_in_grad = np.zeros((batch_size, seq_length, self.vocab_size))
        for t in reversed(range(seq_length)):
            x_out_grad = x_seq_out_grad[:, t, :]
            grad_out, h_in_grad = self.cells[t].backward(
                x_out_grad, h_in_grad, self.params
            )
            x_seq_in_grad[:, t, :] = grad_out
        return x_seq_in_grad


class LSTMNode:
    """An LSTM computation for one time step of a batch."""

    def __init__(self) -> None:
        """Initialize the cache used for backpropagation."""
        self.X_in: ndarray | None = None
        self.C_in: ndarray | None = None
        self.Z: ndarray | None = None
        self.f: ndarray | None = None
        self.i: ndarray | None = None
        self.C_bar: ndarray | None = None
        self.o: ndarray | None = None
        self.C_out: ndarray | None = None
        self.H_out: ndarray | None = None
        self.X_out: ndarray | None = None

    def forward(
        self,
        X_in: ndarray,
        H_in: ndarray,
        C_in: ndarray,
        params_dict: dict[str, dict[str, ndarray]],
    ) -> tuple[ndarray, ndarray, ndarray]:
        """Run one LSTM time step.

        :param X_in: Input of shape (batch, input_size).
        :param H_in: Previous hidden state of shape (batch, hidden_size).
        :param C_in: Previous cell state of shape (batch, hidden_size).
        :param params_dict: Parameter values and accumulated derivatives.
        :returns: Output scores, hidden state, and cell state.
        """
        self.X_in, self.C_in = X_in, C_in
        self.Z = np.column_stack((X_in, H_in))

        def gate(name: str) -> ndarray:
            return (
                self.Z @ params_dict[f"W_{name}"]["value"]
                + params_dict[f"B_{name}"]["value"]
            )

        self.f = sigmoid(gate("f"))
        self.i = sigmoid(gate("i"))
        self.C_bar = tanh(gate("c"))
        self.o = sigmoid(gate("o"))
        self.C_out = self.f * C_in + self.i * self.C_bar
        self.H_out = self.o * tanh(self.C_out)
        self.X_out = (
            self.H_out @ params_dict["W_v"]["value"] + params_dict["B_v"]["value"]
        )
        return self.X_out, self.H_out, self.C_out

    def backward(
        self,
        X_out_grad: ndarray,
        H_out_grad: ndarray,
        C_out_grad: ndarray,
        params_dict: dict[str, dict[str, ndarray]],
    ) -> tuple[ndarray, ndarray, ndarray]:
        """Accumulate parameter gradients for one LSTM time step.

        :param X_out_grad: Gradient of the output scores.
        :param H_out_grad: Gradient of the outgoing hidden state.
        :param C_out_grad: Gradient of the outgoing cell state.
        :param params_dict: Parameter values and derivatives to accumulate into.
        :returns: Gradients of the input, previous hidden state, and previous cell state.
        """
        assert_same_shape(X_out_grad, self.X_out)
        assert_same_shape(H_out_grad, self.H_out)
        assert_same_shape(C_out_grad, self.C_out)
        params_dict["W_v"]["deriv"] += self.H_out.T @ X_out_grad
        params_dict["B_v"]["deriv"] += X_out_grad.sum(axis=0)
        dh = X_out_grad @ params_dict["W_v"]["value"].T + H_out_grad
        tanh_c = tanh(self.C_out)
        dc = C_out_grad + dh * self.o * (1 - tanh_c**2)
        gate_grads = {
            "f": dc * self.C_in * self.f * (1 - self.f),
            "i": dc * self.C_bar * self.i * (1 - self.i),
            "c": dc * self.i * (1 - self.C_bar**2),
            "o": dh * tanh_c * self.o * (1 - self.o),
        }
        dz = np.zeros_like(self.Z)
        for name, grad in gate_grads.items():
            params_dict[f"W_{name}"]["deriv"] += self.Z.T @ grad
            params_dict[f"B_{name}"]["deriv"] += grad.sum(axis=0)
            dz += grad @ params_dict[f"W_{name}"]["value"].T
        size = self.X_in.shape[1]
        return dz[:, :size], dz[:, size:], dc * self.f


class LSTMLayer(RNNLayer):
    """A recurrent layer that carries hidden and cell states through time."""

    def __init__(
        self, hidden_size: int, output_size: int, weight_scale: float | None = None
    ) -> None:
        """Configure an LSTM layer with zero initial states.

        :param hidden_size: Number of hidden and cell state features.
        :param output_size: Number of output features at each time step.
        :param weight_scale: Normal initialization standard deviation; if None, use fan-in scaling for weights and zero biases.
        """
        super().__init__(hidden_size, output_size, weight_scale)
        self.start_C: ndarray = np.zeros((1, hidden_size))

    def _init_params(self, inputs: ndarray) -> None:
        self.vocab_size = inputs.shape[2]
        self.cells = [LSTMNode() for _ in range(inputs.shape[1])]
        shapes = {}
        for gate in ("f", "i", "c", "o"):
            shapes[f"W_{gate}"] = (self.vocab_size + self.hidden_size, self.hidden_size)
            shapes[f"B_{gate}"] = (1, self.hidden_size)
        shapes["W_v"] = (self.hidden_size, self.output_size)
        shapes["B_v"] = (1, self.output_size)
        self._initialize_parameters(shapes)

    def reset_hidden_state(self) -> None:
        """Reset the initial hidden and cell states for the next batch."""
        super().reset_hidden_state()
        self.start_C = np.zeros((1, self.hidden_size))

    def forward(self, x_seq_in: ndarray) -> ndarray:
        """Run the LSTM over a sequence batch.

        Final hidden and cell states are averaged to initialize the next batch.

        :param x_seq_in: Input of shape (batch, sequence, input_size).
        :returns: Scores of shape (batch, sequence, output_size).
        """
        if self.first:
            self._init_params(x_seq_in)
            self.first = False
        batch_size, seq_length = x_seq_in.shape[:2]
        h = np.repeat(self.start_H, batch_size, axis=0)
        c = np.repeat(self.start_C, batch_size, axis=0)
        output = np.zeros((batch_size, seq_length, self.output_size))
        for t in range(seq_length):
            output[:, t, :], h, c = self.cells[t].forward(
                x_seq_in[:, t, :], h, c, self.params
            )
        self.start_H = h.mean(axis=0, keepdims=True)
        self.start_C = c.mean(axis=0, keepdims=True)
        return output

    def backward(self, x_seq_out_grad: ndarray) -> ndarray:
        """Backpropagate through the preceding forward pass.

        :param x_seq_out_grad: Output gradient of shape (batch, sequence, output_size).
        :returns: Input gradient of shape (batch, sequence, input_size).
        """
        batch_size, seq_length = x_seq_out_grad.shape[:2]
        dh = np.zeros((batch_size, self.hidden_size))
        dc = np.zeros_like(dh)
        dx = np.zeros((batch_size, seq_length, self.vocab_size))
        for t in reversed(range(seq_length)):
            dx[:, t, :], dh, dc = self.cells[t].backward(
                x_seq_out_grad[:, t, :], dh, dc, self.params
            )
        return dx


class GRUNode:
    """A gated recurrent unit computation for one time step of a batch."""

    def __init__(self) -> None:
        """Initialize the cache used for backpropagation."""
        self.X_in: ndarray | None = None
        self.H_in: ndarray | None = None
        self.r: ndarray | None = None
        self.u: ndarray | None = None
        self.h_reset: ndarray | None = None
        self.h_bar: ndarray | None = None
        self.H_out: ndarray | None = None
        self.X_out: ndarray | None = None

    def forward(
        self, X_in: ndarray, H_in: ndarray, params_dict: dict[str, dict[str, ndarray]]
    ) -> tuple[ndarray, ndarray]:
        """Run one GRU time step.

        :param X_in: Input of shape (batch, input_size).
        :param H_in: Previous hidden state of shape (batch, hidden_size).
        :param params_dict: Parameter values and accumulated derivatives.
        :returns: Output scores and hidden state.
        """
        self.X_in, self.H_in = X_in, H_in

        def gate(name: str) -> ndarray:
            return (
                X_in @ params_dict[f"W_x{name}"]["value"]
                + H_in @ params_dict[f"W_h{name}"]["value"]
                + params_dict[f"B_{name}"]["value"]
            )

        self.r = sigmoid(gate("r"))
        self.u = sigmoid(gate("u"))
        self.h_reset = self.r * H_in
        self.h_bar = tanh(
            X_in @ params_dict["W_xh"]["value"]
            + self.h_reset @ params_dict["W_hh"]["value"]
            + params_dict["B_h"]["value"]
        )
        self.H_out = self.u * H_in + (1 - self.u) * self.h_bar
        self.X_out = (
            self.H_out @ params_dict["W_v"]["value"] + params_dict["B_v"]["value"]
        )
        return self.X_out, self.H_out

    def backward(
        self,
        X_out_grad: ndarray,
        H_out_grad: ndarray,
        params_dict: dict[str, dict[str, ndarray]],
    ) -> tuple[ndarray, ndarray]:
        """Accumulate parameter gradients for one GRU time step.

        :param X_out_grad: Gradient of the output scores.
        :param H_out_grad: Gradient of the outgoing hidden state.
        :param params_dict: Parameter values and derivatives to accumulate into.
        :returns: Gradients of the input and previous hidden state.
        """
        assert_same_shape(X_out_grad, self.X_out)
        assert_same_shape(H_out_grad, self.H_out)
        params_dict["W_v"]["deriv"] += self.H_out.T @ X_out_grad
        params_dict["B_v"]["deriv"] += X_out_grad.sum(axis=0)
        dh = X_out_grad @ params_dict["W_v"]["value"].T + H_out_grad
        du = dh * (self.H_in - self.h_bar) * self.u * (1 - self.u)
        dh_bar = dh * (1 - self.u) * (1 - self.h_bar**2)
        params_dict["W_xh"]["deriv"] += self.X_in.T @ dh_bar
        params_dict["W_hh"]["deriv"] += self.h_reset.T @ dh_bar
        params_dict["B_h"]["deriv"] += dh_bar.sum(axis=0)
        dx = dh_bar @ params_dict["W_xh"]["value"].T
        dh_reset = dh_bar @ params_dict["W_hh"]["value"].T
        dh_in = dh * self.u + dh_reset * self.r
        dr = dh_reset * self.H_in * self.r * (1 - self.r)
        for name, grad in (("r", dr), ("u", du)):
            params_dict[f"W_x{name}"]["deriv"] += self.X_in.T @ grad
            params_dict[f"W_h{name}"]["deriv"] += self.H_in.T @ grad
            params_dict[f"B_{name}"]["deriv"] += grad.sum(axis=0)
            dx += grad @ params_dict[f"W_x{name}"]["value"].T
            dh_in += grad @ params_dict[f"W_h{name}"]["value"].T
        return dx, dh_in


class GRULayer(RNNLayer):
    """A GRU layer with shared gate parameters across sequence steps."""

    def __init__(
        self, hidden_size: int, output_size: int, weight_scale: float | None = None
    ) -> None:
        """Configure a GRU layer.

        :param hidden_size: Number of hidden-state features.
        :param output_size: Number of output features at each time step.
        :param weight_scale: Normal initialization standard deviation; if None, use fan-in scaling for weights and zero biases.
        """
        super().__init__(hidden_size, output_size, weight_scale)

    def _init_params(self, inputs: ndarray) -> None:
        self.vocab_size = inputs.shape[2]
        self.cells = [GRUNode() for _ in range(inputs.shape[1])]
        shapes = {}
        for gate in ("r", "u", "h"):
            shapes[f"W_x{gate}"] = (self.vocab_size, self.hidden_size)
            shapes[f"W_h{gate}"] = (self.hidden_size, self.hidden_size)
            shapes[f"B_{gate}"] = (1, self.hidden_size)
        shapes["W_v"] = (self.hidden_size, self.output_size)
        shapes["B_v"] = (1, self.output_size)
        self._initialize_parameters(shapes)


class RNNModel:
    """A stack of recurrent layers paired with a sequence loss."""

    def __init__(
        self, layers: list[RNNLayer], sequence_length: int, vocab_size: int, loss: Loss
    ) -> None:
        """Configure a stack of recurrent layers and its loss.

        :param layers: Recurrent layers in forward-pass order.
        :param sequence_length: Training sequence length in time steps.
        :param vocab_size: Number of character vocabulary entries.
        :param loss: Loss function used to compare scores with targets.
        """
        self.layers = layers
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.loss = loss
        for layer in self.layers:
            layer.sequence_length = self.sequence_length

    def forward(self, x_batch: ndarray) -> ndarray:
        """Run a batch through the recurrent layers.

        :param x_batch: Input of shape (batch, sequence, input_size).
        :returns: Final layer scores of shape (batch, sequence, output_size).
        """
        for layer in self.layers:
            x_batch = layer.forward(x_batch)
        return x_batch

    def backward(self, loss_grad: ndarray) -> ndarray:
        """Backpropagate through the layers in reverse order.

        :param loss_grad: Gradient with respect to the final layer output.
        :returns: Gradient with respect to the model input.
        """
        for layer in reversed(self.layers):
            loss_grad = layer.backward(loss_grad)
        return loss_grad

    def single_step(self, x_batch: ndarray, y_batch: ndarray) -> float | int:
        """Compute the loss and parameter gradients without updating weights.

        :param x_batch: Input batch of shape (batch, sequence, input_size).
        :param y_batch: Target array with the same shape as the model output.
        :returns: Loss for the batch.
        """
        x_batch_out = self.forward(x_batch)
        loss = self.loss.forward(x_batch_out, y_batch)
        loss_grad = self.loss.backward()
        for layer in self.layers:
            layer.clear_gradients()
        self.backward(loss_grad)
        return loss


class RNNOptimizer:
    """Base optimizer for recurrent-layer parameters and optional gradient clipping."""

    def __init__(self, lr: float = 0.01, gradient_clipping: bool = True) -> None:
        """Configure an optimizer.

        :param lr: Learning rate for parameter updates.
        :param gradient_clipping: Whether to clip each gradient element to [-2, 2].
        """
        self.lr = lr
        self.gradient_clipping = gradient_clipping
        self.first: bool = True
        self.model: RNNModel | None = None

    def step(self) -> None:
        """Update the attached model's parameters using their accumulated gradients."""

        for layer in self.model.layers:
            for key in layer.params:
                if self.gradient_clipping:
                    np.clip(
                        layer.params[key]["deriv"], -2, 2, layer.params[key]["deriv"]
                    )

                self._update_rule(
                    param=layer.params[key]["value"], grad=layer.params[key]["deriv"]
                )

    def _update_rule(self, **kwargs: ndarray) -> None:
        raise NotImplementedError()


class SGD(RNNOptimizer):
    """Stochastic gradient descent for recurrent-layer parameters."""

    def __init__(self, lr: float = 0.01, gradient_clipping: bool = True) -> None:
        """Configure stochastic gradient descent.

        :param lr: Learning rate for parameter updates.
        :param gradient_clipping: Whether to clip each gradient element to [-2, 2].
        """
        super().__init__(lr, gradient_clipping)

    def _update_rule(self, **kwargs: ndarray) -> None:

        update = self.lr * kwargs["grad"]
        kwargs["param"] -= update


class AdaGrad(RNNOptimizer):
    """AdaGrad optimizer with a separate squared-gradient accumulator per parameter."""

    def __init__(self, lr: float = 0.01, gradient_clipping: bool = True) -> None:
        """Configure AdaGrad.

        :param lr: Base learning rate for parameter updates.
        :param gradient_clipping: Whether to clip each gradient element to [-2, 2].
        """
        super().__init__(lr, gradient_clipping)
        self.eps: float = 1e-7
        self.sum_squares: dict[int, dict[str, ndarray]] = {}

    def step(self) -> None:
        """Accumulate squared gradients and update the attached model's parameters."""
        if self.first:
            self.sum_squares = {}
            for i, layer in enumerate(self.model.layers):
                self.sum_squares[i] = {}
                for key in layer.params.keys():
                    self.sum_squares[i][key] = np.zeros_like(layer.params[key]["value"])

            self.first = False

        for i, layer in enumerate(self.model.layers):
            for key in layer.params.keys():
                if self.gradient_clipping:
                    np.clip(
                        layer.params[key]["deriv"], -2, 2, layer.params[key]["deriv"]
                    )

                self._update_rule(
                    param=layer.params[key]["value"],
                    grad=layer.params[key]["deriv"],
                    sum_square=self.sum_squares[i][key],
                )

    def _update_rule(self, **kwargs: ndarray) -> None:

        # Update running sum of squares
        kwargs["sum_square"] += self.eps + np.power(kwargs["grad"], 2)

        # Scale learning rate by running sum of squareds=5
        lr = np.divide(self.lr, np.sqrt(kwargs["sum_square"]))

        # Use this to update parameters
        kwargs["param"] -= lr * kwargs["grad"]


class RNNTrainer:
    """Prepare character batches, train a recurrent model, and sample text."""

    def __init__(
        self,
        text_file: str,
        model: RNNModel,
        optimizer: RNNOptimizer,
        batch_size: int = 32,
    ) -> None:
        """Read a corpus and attach an optimizer to the model.

        :param text_file: Path to the character-level training corpus.
        :param model: Recurrent model to train.
        :param optimizer: Optimizer used to update the model parameters.
        :param batch_size: Number of overlapping sequences in each batch.
        """
        with open(text_file, "r") as f:
            self.data: str = f.read()
        self.model = model
        self.chars: list[str] = list(set(self.data))
        self.vocab_size: int = len(self.chars)
        self.char_to_idx: dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char: dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}
        self.sequence_length: int = self.model.sequence_length
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.optimizer.model = model

    def _generate_inputs_targets(self, start_pos: int) -> tuple[ndarray, ndarray]:

        inputs_indices = np.zeros((self.batch_size, self.sequence_length), dtype=int)
        targets_indices = np.zeros((self.batch_size, self.sequence_length), dtype=int)

        for i in range(self.batch_size):
            inputs_indices[i, :] = np.array(
                [
                    self.char_to_idx[ch]
                    for ch in self.data[
                        start_pos + i : start_pos + self.sequence_length + i
                    ]
                ]
            )
            targets_indices[i, :] = np.array(
                [
                    self.char_to_idx[ch]
                    for ch in self.data[
                        start_pos + 1 + i : start_pos + self.sequence_length + 1 + i
                    ]
                ]
            )

        return inputs_indices, targets_indices

    def _generate_one_hot_array(self, indices: ndarray) -> ndarray:
        """
        param indices: numpy array of shape (batch_size, sequence_length)
        return batch - numpy array of shape (batch_size, sequence_length, vocab_size)
        """
        batch = []
        for seq in indices:
            one_hot_sequence = np.zeros((self.sequence_length, self.vocab_size))

            for i in range(self.sequence_length):
                one_hot_sequence[i, seq[i]] = 1.0

            batch.append(one_hot_sequence)

        return np.stack(batch)

    def sample_output(self, input_char: int, sample_length: int) -> str:
        """Sample text from a copy of the model.

        The copied model retains its current recurrent states.

        :param input_char: Vocabulary index of the seed character.
        :param sample_length: Number of characters to generate.
        :returns: Generated text, excluding the seed character.
        """
        indices = []

        sample_model = deepcopy(self.model)

        for i in range(sample_length):
            input_char_batch = np.zeros((1, 1, self.vocab_size))

            input_char_batch[0, 0, input_char] = 1.0

            x_batch_out = sample_model.forward(input_char_batch)

            x_softmax = batch_softmax(x_batch_out)

            input_char = np.random.choice(range(self.vocab_size), p=x_softmax.ravel())

            indices.append(input_char)

        txt = "".join(self.idx_to_char[idx] for idx in indices)
        return txt

    def train(self, num_iterations: int, sample_every: int = 100) -> None:
        """Train on text batches and periodically display loss and generated text.

        :param num_iterations: Number of parameter updates to perform.
        :param sample_every: Interval in updates for plotting and sampling; must be nonzero.
        """
        from IPython import display
        from matplotlib import pyplot as plt

        plt.style.use("seaborn-v0_8-white")

        plot_iter = np.zeros((0,))
        plot_loss = np.zeros((0,))

        num_iter = 0
        start_pos = 0

        moving_average = deque(maxlen=100)
        while num_iter < num_iterations:
            if start_pos + self.sequence_length + self.batch_size + 1 > len(self.data):
                start_pos = 0

            ## Update the model
            inputs_indices, targets_indices = self._generate_inputs_targets(start_pos)

            inputs_batch, targets_batch = (
                self._generate_one_hot_array(inputs_indices),
                self._generate_one_hot_array(targets_indices),
            )

            loss = self.model.single_step(inputs_batch, targets_batch)
            self.optimizer.step()

            moving_average.append(loss)
            ma_loss = np.mean(moving_average)

            start_pos += self.batch_size

            plot_iter = np.append(plot_iter, [num_iter])
            plot_loss = np.append(plot_loss, [ma_loss])

            if num_iter % sample_every == 0:
                plt.plot(plot_iter, plot_loss)
                display.clear_output(wait=True)
                plt.show()

                sample_text = self.sample_output(
                    self.char_to_idx[self.data[start_pos]], 200
                )
                print(sample_text)

            num_iter += 1


class Loss:
    """Base class for a loss that caches predictions for its backward pass."""

    def __init__(self) -> None:
        """Initialize the forward and backward caches."""
        self.prediction: ndarray | None = None
        self.target: ndarray | None = None
        self.output: float | None = None
        self.input_grad: ndarray | None = None

    def forward(self, prediction: ndarray, target: ndarray) -> float:
        """Cache predictions and targets and compute the loss.

        :param prediction: Model predictions.
        :param target: Target array with the same shape as prediction.
        :returns: Computed loss.
        """

        assert_same_shape(prediction, target)

        self.prediction = prediction
        self.target = target

        self.output = self._output()

        return self.output

    def backward(self) -> ndarray:
        """Return the loss gradient with respect to the cached predictions."""

        self.input_grad = self._input_grad()

        assert_same_shape(self.prediction, self.input_grad)

        return self.input_grad

    def _output(self) -> float:
        raise NotImplementedError()

    def _input_grad(self) -> ndarray:
        raise NotImplementedError()


class SoftmaxCrossEntropyLoss(Loss):
    """Summed categorical cross-entropy computed from logits."""

    def __init__(self, eps: float = 1e-9) -> None:
        """Configure categorical cross-entropy from logits.

        :param eps: Retained for compatibility; not used in the calculation.
        """
        super().__init__()
        self.eps = eps
        self.single_class: bool = False
        self.softmax_preds: ndarray | None = None

    def _output(self) -> float:

        log_probs = self.prediction - logsumexp(self.prediction, axis=-1, keepdims=True)
        self.softmax_preds = np.exp(log_probs)
        return -np.sum(self.target * log_probs)

    def _input_grad(self) -> np.ndarray:

        return self.softmax_preds - self.target
