#include "loader.hpp"

loader::loader(const dataset& data, size_t *indices, size_t count)
:	data_(data),
	indices_(indices),
	count_(count),
	cursor_(0),
	owned_(),
	initial_(),
	first_(0)
{
	if (!indices_ || !count_ || count_ > data_.count() || count_ > UINT32_MAX)
		throw std::invalid_argument("loader: bad call");

	for (size_t i = 0; i < count_; i++)
	{
		if (indices_[i] >= data_.count())
			throw std::out_of_range("loader: out of range sample idx");
	}

	initial_.assign(indices_, indices_ + count_);
}

/*
	Fisher Yate algo
	swap the last element with a random element in the left side 
*/
void	loader::shuffle(rng& random)
{
	if (cursor_ != 0)
		throw std::logic_error("loader::shuffle: reset() required");

	for (size_t i = count_; i > 1; i--)
	{
		const size_t rand_idx = (size_t)random.uniform_u32((uint32_t)i);
		std::swap(indices_[i - 1], indices_[rand_idx]);
	}
}

size_t	loader::next(workspace& ws)
{
	if (!has_next())
		throw std::out_of_range("loader::next: no more data");

	// check workspace and dataset dimensions
	const s_workspace_layout& layout = ws.layout();
	if (layout.A[0].cols != data_.input_size() ||
		layout.A[layout.n_layers].cols != data_.n_classes())
		throw std::invalid_argument("loader::next: incompatible workspace");
	
	const size_t	left = remaining();
	const size_t	batch = left < ws.max_batch() ? left : ws.max_batch();

	// important as the batch might change at the last iteration if not even
	ws.set_batch(batch);

	matrix			X = ws.A(0);

	data_.read_batch(indices_ + cursor_, X, ws.labels());

	cursor_ += batch;

	return (batch);
}

void	loader::restore_order(void)
{
	if (owned_.empty())
		std::copy(initial_.begin(), initial_.end(), indices_);
	else
	{
		for (size_t i = 0; i < count_; ++i)
			indices_[i] = first_ + i;
	}
	
	cursor_ = 0;
}

// here you have the choice between a non owned memory 
// or std::vector allocated and destroyed by the class constructor and destructor
loader::loader(const dataset& data)
:	data_(data),
	indices_(NULL),
	count_(data.count()),
	cursor_(0),
	owned_(),
	initial_(),
	first_(0)
{
	if (!count_ || count_ > UINT32_MAX)
		throw std::invalid_argument("loader: invalid count, bad call");

	owned_.resize(count_);
	indices_ = &owned_[0];
	restore_order();
}

loader::loader(const dataset& data, const s_sample_range& range)
:	data_(data),
	indices_(NULL),
	count_(range.count),
	cursor_(0),
	owned_(),
	initial_(),
	first_(range.first)
{
	if (!count_ || count_ > UINT32_MAX || first_ > data_.count() || count_ > data_.count() - first_)
		throw std::invalid_argument("loader: bad call");
	
	owned_.resize(count_);
	indices_ = &owned_[0];
	restore_order();
}
