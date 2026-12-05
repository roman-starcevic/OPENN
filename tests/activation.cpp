#include "../activation/activation.hpp"

#include <cassert>
#include <cmath>
#include <cstring>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

#ifdef DEBUG_MODE
static void test_invalid(const s_activation_ops& ops,
	matrix& grad, const matrix& A)
{
	try
	{
		ops.backward(grad, A);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{ }
}
#endif

int main(void)
{
	const float input[] = {-2, -1, 0, 1, 2, 3};
	const float upstream[] = {1, -2, 3, -4, 5, -6};

	const float expected[MAX_ACT][6] = {
		{0, 0, 0, 1, 2, 3},
		{-2 * LEAKY_RELU_ALPHA, -LEAKY_RELU_ALPHA, 0, 1, 2, 3},
		{0.11920292f, 0.26894142f, 0.5f,
		 0.73105858f, 0.88079708f, 0.95257413f},
		{-0.96402758f, -0.76159416f, 0,
		 0.76159416f, 0.96402758f, 0.99505475f}
	};

	const double eps = 1e-6;
	const double grad_eps = 1e-3;
	const float  h = 1.f / 1024;

	float data[6], grad[6];

	matrix A(data, 2, 3);
	matrix dZ(grad, 2, 3);

	matrix At = A.transpose();
	matrix dZt = dZ.transpose();

	matrix activations[] = {A, At};
	matrix gradients[] = {dZ, dZt};

	for (size_t act = 0; act < MAX_ACT; act++)
	{
		const s_activation_ops ops =
			activation::resolve_activation(static_cast<e_activation>(act));

		// test both row-major and column-major layouts
		for (size_t layout = 0; layout < 2; layout++)
		{
			std::memcpy(data, input, sizeof(data));
			std::memcpy(grad, upstream, sizeof(grad));

			// forward correctness
			ops.forward(activations[layout]);

			for (size_t i = 0; i < 6; i++)
				assert(std::fabs(data[i] - expected[act][i]) < eps);

			// fused derivative and Hadamard product
			ops.backward(gradients[layout], activations[layout]);

			for (size_t i = 0; i < 6; i++)
			{
				// ReLU and Leaky ReLU are not differentiable at zero
				if (input[i] == 0.0f && act == ACT_RELU)
				{
					assert(grad[i] == 0.0f);
					continue;
				}

				if (input[i] == 0.0f && act == ACT_LEAKY_RELU)
				{
					assert(std::fabs(grad[i]
						- upstream[i] * LEAKY_RELU_ALPHA) < eps);
					continue;
				}

				// gradient check using central finite differences
				float plus = input[i] + h;
				float minus = input[i] - h;

				matrix p(&plus, 1, 1);
				matrix m(&minus, 1, 1);

				ops.forward(p);
				ops.forward(m);

				const double numerical =
					((double)plus - minus) / (2 * h);

				assert(std::fabs(
					numerical * upstream[i] - grad[i]) < grad_eps);
			}
		}

		#ifdef DEBUG_MODE
			matrix empty;
			matrix wrong(grad, 3, 2);
			matrix incompatible = wrong.transpose();

			test_invalid(ops, empty, A);
			test_invalid(ops, wrong, A);
			test_invalid(ops, incompatible, A);
		#endif
	}

	// sigmoid numerical stability
	float extreme[] = {-1000.0f, 1000.0f};
	matrix S(extreme, 1, 2);

	activation::sigmoid(S);

	assert(extreme[0] == 0.0f);
	assert(extreme[1] == 1.0f);

	return (0);
}