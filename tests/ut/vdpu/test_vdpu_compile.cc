#include <gtest/gtest.h>

TEST(VdpuCompileTest, ConfigurationAvailability) {
    #if defined(VDPU_MOCKUP) || defined(KNOWHERE_WITH_VDPU)
        EXPECT_TRUE(true);
    #else
        FAIL() << "Neither VDPU_MOCKUP nor VDPU is defined - VDPU functionality unavailable";
    #endif
}

TEST(VdpuCompileTest, MockupConsistency) {
    #if defined(VDPU_MOCKUP)
        #if defined(KNOWHERE_WITH_VDPU)
            EXPECT_TRUE(true);
        #else
            FAIL() << "VDPU_MOCKUP defined without WITH_VDPU - inconsistent configuration";
        #endif
    #endif
}