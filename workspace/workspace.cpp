#include "workspace.hpp"

s_workspace_layout	compute_ws_layout(const s_model_spec& spec, size_t max_batch, bool training)
{
	if (!valid_spec(spec))
		throw std::invalid_argument("compute_ws_layout: invalid spec");

	if (!max_batch || max_batch > MAX_ROWS)
		throw std::invalid_argument("compute_ws_layout: invalid batch");

	size_t				cursor = 0;
	s_workspace_layout	l = {};

	l.max_batch = max_batch;
	l.n_layers = spec.n_hidden + 1;
	l.training = training;

	// forward Z|A matrices
	// including input (X|A0) dim: [B, Neurons]
	reserve_mem_region(cursor, l.A[0], max_batch, spec.input_size);

	// hidden layers
	for (size_t i = 0; i < spec.n_hidden; i++)
		reserve_mem_region(cursor, l.A[i + 1], max_batch, spec.hidden[i].neurons);

	// output logits Zf
	reserve_mem_region(cursor, l.A[l.n_layers], max_batch, spec.output_size);

	// backward gradients dZ dW and db
	if (training)
	{
		for (size_t i = 0; i < l.n_layers; i++)
		{
			const size_t	in = l.A[i].cols;
			const size_t	out = l.A[i + 1].cols;

			reserve_mem_region(cursor, l.dZ[i], max_batch, out);
			reserve_mem_region(cursor, l.dW[i], out, in);
			reserve_mem_region(cursor, l.db[i], 1, out);
		}
	}

	// labels (also usefull for testing, not only for training)
	if (cursor > UINT32_MAX || max_batch > UINT32_MAX - cursor)
		throw std::overflow_error("compute_ws_layout: overflow");

	l.label_offset = cursor;
	cursor += max_batch;

	// finalize struct
	l.total_bytes = cursor;

	return (l);
}

matrix	workspace::view(const s_mem_region& region, size_t rows)
{
	return (matrix((float*)(addr_ + region.offset), rows, region.cols));
}

workspace::workspace(const s_model_spec& spec, size_t max_batch, bool training)
:	spec_(spec),
	layout_(compute_ws_layout(spec_, max_batch, training)),
	batch_(max_batch),
	addr_(NULL)
{
	addr_ = (uint8_t*)mmap(NULL, layout_.total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (addr_ == MAP_FAILED)
		throw std::bad_alloc();
}

workspace::~workspace(void)
{
	if (addr_ && addr_ != MAP_FAILED)
		munmap(addr_, layout_.total_bytes);
}

void	workspace::set_batch(size_t batch)
{
	// keep in realese
	if (!batch || batch > layout_.max_batch)
		throw std::invalid_argument("workspace::set_batch: invalid batch size");

	batch_ = batch;
}

size_t	workspace::batch(void)								const
{	return (batch_);	}

size_t	workspace::max_batch(void)							const
{	return (layout_.max_batch);	}

matrix	workspace::A(size_t idx)
{
	#ifdef DEBUG_MODE
		if (idx > layout_.n_layers)
			throw std::out_of_range("workspace::A: invalid A access");
	#endif

	return (view(layout_.A[idx], batch_));
}

matrix	workspace::dZ(size_t idx)
{
	#ifdef DEBUG_MODE
		if (!layout_.training || idx >= layout_.n_layers)
			throw std::out_of_range("workspace::dZ: invalid dZ access");
	#endif

	return (view(layout_.dZ[idx], batch_));
}

matrix	workspace::dW(size_t idx)
{
	#ifdef DEBUG_MODE
		if (!layout_.training || idx >= layout_.n_layers)
			throw std::out_of_range("workspace::dW: invalid dW access");
	#endif
	
	return (view(layout_.dW[idx], layout_.dW[idx].rows));
}

matrix	workspace::db(size_t idx)
{
	#ifdef DEBUG_MODE
		if (!layout_.training || idx >= layout_.n_layers)
			throw std::out_of_range("workspace::db: invalid db access");
	#endif
	
	return (view(layout_.db[idx], 1));
}

uint8_t	*workspace::labels(void)
{	return (addr_ + layout_.label_offset);	}

bool	workspace::training(void)							const
{	return (layout_.training);	}

bool	workspace::compatible(const s_model_spec& spec)		const
{	return (equal_spec(spec_, spec));	}

size_t	workspace::total_bytes(void)						const
{	return (layout_.total_bytes);	}

size_t	workspace::n_layers(void)							const
{	return (layout_.n_layers);	}

const s_workspace_layout&	workspace::layout(void)			const
{	return (layout_);	}
