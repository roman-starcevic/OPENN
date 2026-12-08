int main()
{
	return (0);
}

// #include "../inferer/inferer.hpp"
// #include "../minitensor/minitensor.hpp"
// #include "idx_fixture.hpp"
// #include <cstring>
// #include <limits>
// #include <iostream>

// // Temporary file lives inside the IDX fixture directory.
// struct model_file
// {
// 	std::string path;
// 	explicit model_file(const idx_fixture& f)
// 	: path(std::string(f.images()) + ".model.mt") {}
// 	~model_file() { unlink(path.c_str()); }
// };

// static void test_predict(inferer& model)
// {
// 	float x[5 * 784] = {}, transposed[5 * 784] = {};
// 	for (size_t r = 0; r < 5; ++r)
// 		for (size_t c = 0; c < 784; ++c)
// 			transposed[c*5+r] = x[r*784+c] = idx_fixture::pixel(r,c)/255.0f;
// 	uint8_t raw[7] = {99,99,99,99,99,99,99}, strided[5];
// 	model.predict(x, 5, raw+1); // Batch size 2: 2 + 2 + 1.
// 	const matrix t(transposed, 784, 5);
// 	model.predict(t.transpose(), strided);
// 	assert(raw[0] == 99 && raw[6] == 99);
// 	for (size_t i = 0; i < 5; ++i)
// 		assert(raw[i+1] == i && strided[i] == i);
// 	model.predict(NULL, 0, NULL);
// 	try { model.predict(NULL, 1, raw); assert(false); }
// 	catch (const std::invalid_argument&) {}
// 	x[0] = std::numeric_limits<float>::quiet_NaN();
// 	try { model.predict(x, 1, raw); assert(false); }
// 	catch (const std::invalid_argument&) {}
// }

// static void test_evaluate(inferer& model, loader& data)
// {
// 	// For sample i, logits are 2*c*i - c*c: class i uniquely wins.
// 	double expected = 0;
// 	for (int i = 0; i < 5; ++i)
// 	{
// 		double sum = 0;
// 		for (int c = 0; c < 5; ++c)
// 			sum += std::exp(-(double)((c-i)*(c-i)));
// 		expected += std::log(sum) / 5;
// 	}
// 	const s_metrics m = model.evaluate(data);
// 	assert(m.n_samples == 5 && m.n_correct == 5);
// 	assert(m.accuracy() == 1.0);
// 	assert(std::fabs(m.loss - expected) < 1e-5);
// }

// int main()
// {
// 	idx_fixture f;
// 	const s_dataset_opt opt = {5, 1, false};
// 	const dataset ds(f.images(), f.labels(), opt);
// 	loader data(ds);
// 	const s_model_spec spec = {784, 5, 0, {}};
// 	minitensor source(spec);
// 	const s_layer_layout& l = source.layout().layers[0];
// 	float* w = reinterpret_cast<float*>(source.data_ui8() + l.W.offset);
// 	float* b = reinterpret_cast<float*>(source.data_ui8() + l.b.offset);
// 	std::memset(source.data_ui8(), 0, source.layout().byte_size);
// 	for (size_t c = 0; c < 5; ++c)
// 	{
// 		w[c*784] = 25.5f * c;
// 		b[c] = -(float)(c*c);
// 	}
// 	model_file file(f);
// 	source.save(file.path.c_str());
// 	inferer model(file.path.c_str(), 2);
// 	test_predict(model);
// 	test_evaluate(model, data);
// }
