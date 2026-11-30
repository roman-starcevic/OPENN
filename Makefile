CXX      := c++
CXXFLAGS := -std=c++98 -Wall -Wextra -Werror -g
CPPFLAGS := -I. -DDEBUG_MODE

BUILD    := build

SRC      := matrix/matrix.cpp \
			matrix/operations.cpp \
			loss/loss.cpp
	
OBJ      := $(SRC:%.cpp=$(BUILD)/%.o)
DEP      := $(OBJ:.o=.d)

#			$(patsubst PATTERN, REPLACEMENT, TEXT)
APPS     := $(patsubst apps/%.cpp,$(BUILD)/apps/%,$(wildcard apps/*.cpp))
TESTS    := $(patsubst tests/%.cpp,$(BUILD)/tests/%,$(wildcard tests/*.cpp))

all: $(OBJ) $(APPS)
	@echo "Build complete."

$(BUILD)/%.o: %.cpp
	@mkdir -p $(@D)
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/apps/%: $(BUILD)/apps/%.o $(OBJ)
	@$(CXX) $^ -o $@

$(BUILD)/tests/%: $(BUILD)/tests/%.o $(OBJ)
	@$(CXX) $^ -o $@

test: $(TESTS)
	@set -e; for t in $(TESTS); do \
		./$$t; \
		echo "[OK] $$t"; \
	done

clean:
	@rm -rf $(BUILD)
	@echo "Build directory removed."

-include $(DEP) $(addsuffix .d,$(APPS) $(TESTS))

.SECONDARY:
.PHONY: all test clean
