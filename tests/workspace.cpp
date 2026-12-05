#include "../workspace/workspace.hpp"
#include "../activation/activation.hpp"

#include <cassert>
#include <stdexcept>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

static const s_model_spec	spec = {
    3, 2, 2,
    {
        {5, ACT_RELU},
        {7, ACT_SIGMOID}
    }
};

static void	check_matrix(const matrix& m, size_t rows, size_t cols)
{
    assert(m.get_row() == rows);
    assert(m.get_col() == cols);
    assert(m.contiguous_rows());

    assert((uintptr_t)m.get_data() % MEM_ALIGNMENT == 0);
}

static void	test_layout(void)
{
    s_workspace_layout	l;
	
	l = compute_ws_layout(spec, 4, true);

    assert(l.n_layers == 3);
    assert(l.max_batch == 4);
    assert(l.training);

    // fwd
    assert(l.A[0].offset == 0);
    assert(l.A[1].offset == 64);
    assert(l.A[2].offset == 192);
    assert(l.A[3].offset == 320);

    // bwd
    assert(l.dZ[0].offset == 384);
    assert(l.dW[0].offset == 512);
    assert(l.db[0].offset == 576);

    assert(l.dZ[1].offset == 640);
    assert(l.dW[1].offset == 768);
    assert(l.db[1].offset == 960);

    assert(l.dZ[2].offset == 1024);
    assert(l.dW[2].offset == 1088);
    assert(l.db[2].offset == 1152);

    assert(l.label_offset == 1160);
    assert(l.total_bytes == 1164);
}

static void test_training(void)
{
    workspace	ws(spec, 4, true);

    assert(ws.compatible(spec));
    assert(ws.training());
    assert(ws.batch() == 4);
    assert(ws.max_batch() == 4);

    // fwd shapes
    check_matrix(ws.A(0), 4, 3);
    check_matrix(ws.A(1), 4, 5);
    check_matrix(ws.A(2), 4, 7);
    check_matrix(ws.A(3), 4, 2);

    // bwd shapes
    check_matrix(ws.dZ(0), 4, 5);
    check_matrix(ws.dW(0), 5, 3);
    check_matrix(ws.db(0), 1, 5);

    check_matrix(ws.dZ(1), 4, 7);
    check_matrix(ws.dW(1), 7, 5);
    check_matrix(ws.db(1), 1, 7);

    check_matrix(ws.dZ(2), 4, 2);
    check_matrix(ws.dW(2), 2, 7);
    check_matrix(ws.db(2), 1, 2);

    // memory
    assert(ws.A(0).at(0, 0) == 0.0f);
    assert(ws.dW(0).at(0, 0) == 0.0f);

    // non-owning views
    matrix	X = ws.A(0);

    X.at(0, 0) = 42.0f;
    X.at(3, 2) = 12.0f;

    assert(ws.A(0).at(0, 0) == 42.0f);

    // Independent regions
    assert(ws.A(1).at(0, 0) == 0.0f);

    // Labels
    ws.labels()[0] = 1;

    assert(ws.labels()[0] == 1);

    // Active batch
    ws.set_batch(2);

    check_matrix(ws.A(0), 2, 3);
    check_matrix(ws.A(3), 2, 2);
    check_matrix(ws.dZ(1), 2, 7);

    // Parameter gradients must not change shape
    check_matrix(ws.dW(1), 7, 5);
    check_matrix(ws.db(1), 1, 7);

    // No reallocation
    assert(ws.A(0).get_data() == X.get_data());
    assert(ws.total_bytes() == 1164);

    // Restore full batch
    ws.set_batch(4);

    assert(ws.A(0).at(3, 2) == 12.0f);
}

static void	test_inference(void)
{
    workspace	ws(spec, 4, false);

    assert(!ws.training());
    assert(ws.total_bytes() == 356);

    check_matrix(ws.A(0), 4, 3);
    check_matrix(ws.A(1), 4, 5);
    check_matrix(ws.A(2), 4, 7);
    check_matrix(ws.A(3), 4, 2);

    try
    {
        ws.dZ(0);
        assert(false);
    }
    catch (const std::out_of_range&)
    {	}

    try
    {
        ws.dW(0);
        assert(false);
    }
    catch (const std::out_of_range&)
    {	}

    try
    {
        ws.db(0);
        assert(false);
    }
    catch (const std::out_of_range&)
    {	}
}

static void test_invalid_access(void)
{
    workspace ws(spec, 4, true);

    try
    {
        ws.set_batch(5);
        assert(false);
    }
    catch (const std::invalid_argument&)
    { }

    try
    {
        ws.set_batch(0);
        assert(false);
    }
    catch (const std::invalid_argument&)
    { }

    try
    {
        ws.A(4);
        assert(false);
    }
    catch (const std::out_of_range&)
    { }

    try
    {
        ws.dZ(3);
        assert(false);
    }
    catch (const std::out_of_range&)
    { }

    assert(ws.batch() == 4);
}

static void	test_compatibility(void)
{
    workspace		ws(spec, 4, true);

    s_model_spec	other = spec;

    assert(ws.compatible(other));

    other.hidden[1].neurons = 8;

    assert(!ws.compatible(other));
}

static void	test_no_hidden(void)
{
    const s_model_spec	linear_spec = {3, 2, 0, {} };
    workspace			ws(linear_spec, 4, true);

    check_matrix(ws.A(0), 4, 3);
    check_matrix(ws.A(1), 4, 2);

    check_matrix(ws.dZ(0), 4, 2);
    check_matrix(ws.dW(0), 2, 3);
    check_matrix(ws.db(0), 1, 2);
}

int	main(void)
{
    assert(sizeof(float) == 4);

    test_layout();
    test_training();
    test_inference();
    test_invalid_access();
    test_compatibility();
    test_no_hidden();

    return (0);
}
