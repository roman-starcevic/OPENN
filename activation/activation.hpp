#pragma once

#include <stdexcept>
#include <cmath>

#include "../matrix/matrix.hpp"

#define MAX_ACT				4
#define LEAKY_RELU_ALPHA	0.1f // might want to make it configurable

#ifdef DEBUG_MODE
# include <stdexcept>
#endif

enum	e_activation
{
	ACT_RELU,
	ACT_LEAKY_RELU,
	ACT_SIGMOID,
	ACT_TANH
};

typedef void	(*t_activation)(matrix& Z);
typedef void	(*t_activation_derivative)(matrix& dZ, const matrix& A);

struct	s_activation_ops
{
	t_activation			forward;
	t_activation_derivative	backward;
};

/*
	non-instanciable class, used for avoiding
	conflict with std::tanh and other math functions
*/
class activation
{
	private:
		activation(void);

	public:
		static s_activation_ops	resolve_activation(e_activation type);

		static void	relu(matrix& Z);
		static void	relu_derivative_hadamard(matrix& dZ, const matrix& A);
		static void	leaky_relu(matrix& Z);
		static void	leaky_relu_derivative_hadamard(matrix& dZ, const matrix& A);
		static void	tanh(matrix& Z);
		static void	tanh_derivative_hadamard(matrix& dZ, const matrix& A);
		static void	sigmoid(matrix& Z);
		static void	sigmoid_derivative_hadamard(matrix& dZ, const matrix& A);
};
