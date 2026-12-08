CXX      := c++
CXXFLAGS := -std=c++98 -Wall -Wextra -Werror -O3 -march=native -flto -g -fassociative-math -fno-signed-zeros -fno-trapping-math # -fopt-info-vec-optimized -fopt-info-vec-missed
CPPFLAGS := -I. -DPROFILE_MATMUL -DDEBUG_MODE

BUILD    := build

SRC      := matrix/matrix.cpp \
			matrix/matmul.cpp \
			matrix/operations.cpp \
			loss/loss.cpp \
			activation/activation.cpp \
			spec/spec.cpp \
			memory/memory.cpp \
			initialization/initialization.cpp \
			minitensor/minitensor.cpp \
			minitensor/minitensor_io.cpp \
			workspace/workspace.cpp \
			mlp/mlp.cpp \
			dataset/dataset.cpp \
			loader/loader.cpp \
			metrics/metrics.cpp \
			trainer/trainer.cpp \
			inferer/inferer.cpp
	
OBJ      := $(SRC:%.cpp=$(BUILD)/%.o)
DEP      := $(OBJ:.o=.d)

#			$(patsubst PATTERN, REPLACEMENT, TEXT)
EXAMPLES := $(patsubst examples/%.cpp,$(BUILD)/examples/%,$(wildcard examples/*.cpp))
APPS     := $(patsubst apps/%.cpp,$(BUILD)/apps/%,$(wildcard apps/*.cpp))
TESTS    := $(patsubst tests/%.cpp,$(BUILD)/tests/%,$(wildcard tests/*.cpp))

all: $(OBJ) $(APPS)
	@echo "Build complete."

$(BUILD)/%.o: %.cpp
	@mkdir -p $(@D)
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/examples/%: $(BUILD)/examples/%.o $(OBJ)
	@$(CXX) $^ -o $@

$(BUILD)/apps/%: $(BUILD)/apps/%.o $(OBJ)
	@$(CXX) $^ -o $@

$(BUILD)/tests/%: $(BUILD)/tests/%.o $(OBJ)
	@$(CXX) $^ -o $@

examples: $(EXAMPLES)
	@echo "Examples built."

test: $(TESTS)
	@set -e; for t in $(TESTS); do \
		./$$t; \
		echo "[OK] $$t"; \
	done

clean:
	@rm -rf $(BUILD)
	@echo "Build directory removed."

-include $(DEP) $(addsuffix .d,$(APPS) $(TESTS) $(EXAMPLES))

.SECONDARY:
.PHONY: all test clean examples
