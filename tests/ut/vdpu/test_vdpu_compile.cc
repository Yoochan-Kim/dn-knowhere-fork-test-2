#include "catch2/catch_test_macros.hpp"
#include "catch2/catch_session.hpp"

TEST_CASE("VDPU configuration availability test", "[VDPU][VDPU_COMPILE]") {
    SECTION("Either VDPU_MOCKUP or WITH_VDPU should be defined") {
        #if defined(VDPU_MOCKUP) || defined(KNOWHERE_WITH_VDPU)
            REQUIRE(true);
        #else
            FAIL("Neither VDPU_MOCKUP nor VDPU is defined - VDPU functionality unavailable");
        #endif
    }
    SECTION("VDPU_MOCKUP should be defined with WITH_VDPU") {
        #if defined(VDPU_MOCKUP)
            #if defined(KNOWHERE_WITH_VDPU)
                REQUIRE(true);
            #else
                FAIL("VDPU_MOCKUP defined without WITH_VDPU - inconsistent configuration");
            #endif
        #endif
    }
}