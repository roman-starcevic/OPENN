#include "loss.hpp"

/*
	Loss calculation:
		- NumericallySoftmax
		- Categorical Cross Entropy (CCE)
		- Gradient initialization

	The input matrice conatains the raw logits
	it is overwritten with softmax probabilities

	dZf receives the gradient of the avg batch loss
	with respect to the original logits

	Operation count:
		exp() = B*N
		log() = B
		div() = B + 1

	the output is the avg loss of the whole batch

	ofc logits and dZf must not overlap
*/
double  loss(matrix& logits, matrix& dZf, const uint8_t *labels)
{
	// cache reused for every sample to avoid recomputing
	double 			exp_cache[MAX_COLS];

	const size_t	B = logits.get_row(); // batch
	const size_t	N = logits.get_col(); // sample

	#ifdef DEBUG_MODE
		if (!B || !N || N > MAX_COLS || !labels || dZf.get_row() != B || dZf.get_col() != N)
			throw std::runtime_error("loss(): bad mat shape");
	#endif

	const double	inv_B = 1.0 / B;
	double			total_loss = 0.0;

	for (size_t r = 0; r < B; r++)
	{
		const uint8_t	label = labels[r];

		#ifdef DEBUG_MODE
			if (label >= N)
				throw std::runtime_error("loss(): invalid label");
		#endif

		/*
			compute max logit (once per sample)

			substracting the max before exp() call
			prevents overflow without changing the
			final softmax probabilities
		*/
		double			max = logits.at(r, 0);

		for (size_t c = 1; c < N; c++)
		{
			if (max < logits.at(r, c))
				max = logits.at(r, c);
		}

		/*
			compute and cache the shifted exponential values
			compute the exp_sum
			the exponenetials are stored in fp64 not using dZf as intermediate storage as it is fp32
		*/
		double			exp_sum = 0.0;

		for (size_t c = 0; c < N; c++)
		{
			exp_cache[c] = std::exp((double)logits.at(r, c) - max);
			exp_sum += exp_cache[c];
		}

		/*
			Categorical Cross Entropy (CCE)

			note in the following example:
				- z represent the raw logits
				- p represent the softmaxed logits

			the general CCE formula is:
				sample_loss = -sum(y[i] * log(p[i])

			as only one class is correct,
			y[i] is zero for every class except the target class

			we can simplify:
				sample_loss = -log(p[label_id])

			and substituing the softmax formula:
				sample_loss = -log(exp(z[label_id] - max) / exp_sum)
			
			using log identities:
				sample_loss = -(log(exp(z[label_id] - max)) - log(exp_sum)
				sample_loss = -(z[label] - max - log(exp_sum))
				sample_loss = max - z[label] + log(exp_sum)

			https://en.wikipedia.org/wiki/List_of_logarithmic_identities
		*/
		total_loss += (max - logits.at(r, label)) + std::log(exp_sum);

		/*
		SOFTMAX logits:

			formula:
				p[i] = exp(z[i] - max) / exp_sum

			as the value are cached:
				p[i] = exp_cache[i] / exp_sum

			as exp_sum is constant we can simplify with:
				inv_sum = 1 / exp_sum
				p[i] = exp_cache[i] * inv_sum


		GRADIENT INIT for Final Layer (dZf)
			
			to compute dZf we need the CCE loss function derivative
			with respect of the logits is:
				dZf[i] = (p[i] - y[i]) / B

			as B is also constant:
				inv_B = 1/ B
				dZf[i] = (p[i] - y[i]) * inv_B
		*/
		const double inv_sum = 1.0 / exp_sum;

		for (size_t c = 0; c < N; c++)
		{
			// p for probanbility is computed once per logit class
			const double p = exp_cache[c] * inv_sum;

			// final score attribution
			logits.at(r, c) = (float)p;

			// (c == label) is y[i]
			dZf.at(r, c) = (float)((p - (c == label)) * inv_B);
		}
	}

	// ret avg of loss for all batchs
	// total_loss / B
	return (total_loss * inv_B);
}

/*
	same numerically stable catagorical cross entropy (CCE)
	but without gradient calculation

	ret avg loss for batch
*/
double	loss_infer(const matrix& logits, const uint8_t *labels)
{
	const size_t	B = logits.get_row(); // batch
	const size_t	N = logits.get_col(); // sample

	#ifdef DEBUG_MODE
		if (!B || !N || N > MAX_COLS || !labels || !logits.get_data())
			throw std::runtime_error("loss_infer(): bad mat shape");
	#endif

	double			total_loss = 0.0;

	for (size_t r = 0; r < B; r++)
	{
		const uint8_t	label = labels[r];

		#ifdef DEBUG_MODE
			if (label >= N)
				throw std::runtime_error("loss_infer(): invalid label");
		#endif

		/*
			compute max logit (once per sample)
		*/
		double			max = logits.at(r, 0);

		for (size_t c = 1; c < N; c++)
		{
			if (max < logits.at(r, c))
				max = logits.at(r, c);
		}

		/*
			compute the exp_sum
		*/
		double			exp_sum = 0.0;

		for (size_t c = 0; c < N; c++)
			exp_sum += std::exp((double)logits.at(r, c) - max);

		total_loss += (max - logits.at(r, label)) + std::log(exp_sum);
	}

	return (total_loss / B);
}
