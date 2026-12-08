#include "../trainer/trainer.hpp"
#include "../minitensor/minitensor.hpp"
#include "idx_fixture.hpp"
#include <cstring>
#include <iostream>
#include <limits>

// Temporary model files are removed before the IDX fixture is destroyed.
struct model_file
{
	std::string path;
	model_file(const idx_fixture& f, const char* suffix)
	: path(std::string(f.images()) + suffix) {}
	~model_file() { unlink(path.c_str()); }
};

static void same_parameters(const minitensor& a, const minitensor& b)
{
	assert(a.layout().byte_size == b.layout().byte_size);
	assert(std::memcmp(a.data_ui8(), b.data_ui8(), a.layout().byte_size) == 0);
}

static void test_update(const dataset& ds, const idx_fixture& f)
{
	const s_model_spec spec = {784, 5, 0, {}};
	trainer model(spec, 2);
	size_t indices[] = {0, 1};
	loader data(ds, indices, 2);
	s_init_config init;
	init.functions[0] = INIT_ZERO;
	assert(!model.ready());
	try { model.train_epoch(data, 0.1f); assert(false); }
	catch (const std::logic_error&) {}
	model.init(init);
	assert(model.ready() && model.n_epochs_completed() == 0);

	const s_metrics before = model.evaluate(data);
	assert(std::fabs(before.loss - std::log(5.0)) < 1e-6);
	assert(before.n_samples == 2 && before.n_correct == 1);
	const s_metrics step = model.train_epoch(data, 0.1f);
	assert(step.n_samples == 2 && step.n_correct == 1);
	assert(std::fabs(step.loss - std::log(5.0)) < 1e-6);
	assert(model.n_epochs_completed() == 1);

	model_file saved(f, ".step.mt"), evaluated(f, ".eval.mt");
	model.save(saved.path.c_str());
	const minitensor mt(saved.path.c_str());
	const s_layer_layout& l = mt.layout().layers[0];
	const float* w = reinterpret_cast<const float*>(mt.data_ui8() + l.W.offset);
	const float* b = reinterpret_cast<const float*>(mt.data_ui8() + l.b.offset);
	// Independent analytic SGD reference: softmax is uniform at zero weights.
	for (size_t c = 0; c < 5; ++c)
	{
		const double g0 = 0.2 - (c == 0);
		const double g1 = 0.2 - (c == 1);
		assert(std::fabs(b[c] + 0.1 * (g0 + g1) / 2) < 1e-6);
		for (size_t j = 0; j < 784; ++j)
		{
			const double x0 = idx_fixture::pixel(0, j) / 255.0;
			const double x1 = idx_fixture::pixel(1, j) / 255.0;
			const double expected = -0.1 * (g0*x0 + g1*x1) / 2;
			assert(std::fabs(w[c*784+j] - expected) < 1e-6);
		}
	}
	assert(model.evaluate(data).loss < before.loss);
	model.save(evaluated.path.c_str());
	const minitensor after(evaluated.path.c_str());
	same_parameters(mt, after); // Evaluation must not update parameters.
	assert(model.n_epochs_completed() == 1);
}

static void test_reproducibility(const dataset& ds, const idx_fixture& f)
{
	const s_model_spec spec = {784, 5, 1, {{4, ACT_TANH}}};
	trainer a(spec, 2), b(spec, 2);
	loader data(ds);
	a.init(42);
	b.init(42);
	s_train_config cfg;
	cfg.n_epochs = 4;
	const s_metrics full = a.train(data, cfg);
	assert(full.n_samples == 20 && a.n_epochs_completed() == 4);
	cfg.n_epochs = 2;
	assert(b.train(data, cfg).n_samples == 10);
	b.evaluate(data);
	assert(b.train(data, cfg).n_samples == 10);
	assert(b.n_epochs_completed() == 4);
	model_file pa(f, ".a.mt"), pb(f, ".b.mt");
	a.save(pa.path.c_str());
	b.save(pb.path.c_str());
	const minitensor ma(pa.path.c_str()), mb(pb.path.c_str());
	same_parameters(ma, mb);

	const float invalid_rates[] = {
		-0.1f, 0.0f, std::numeric_limits<float>::infinity(),
		std::numeric_limits<float>::quiet_NaN()
	};
	for (size_t i = 0; i < sizeof(invalid_rates)/sizeof(invalid_rates[0]); ++i)
	{
		try { b.train_epoch(data, invalid_rates[i]); assert(false); }
		catch (const std::invalid_argument&) {}
		assert(b.ready() && b.n_epochs_completed() == 4);
	}
	model_file unchanged(f, ".unchanged.mt");
	b.save(unchanged.path.c_str());
	const minitensor mc(unchanged.path.c_str());
	same_parameters(mb, mc);
	trainer restored(pa.path.c_str(), 2);
	assert(restored.ready() && restored.n_epochs_completed() == 0);
	assert(restored.evaluate(data).loss == a.evaluate(data).loss);
}

int main()
{
	idx_fixture f;
	const s_dataset_opt opt = {5, 1, false};
	const dataset ds(f.images(), f.labels(), opt);
	test_update(ds, f);
	test_reproducibility(ds, f);
}
