#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

#include <opencv2/core.hpp>
#include <smgl/Metadata.hpp>
#include <smgl/Uuid.hpp>

#include "rt/graph.hpp"
#include "rt/graph/DeformableRegistration.hpp"

namespace fs = std::filesystem;
using Node = rt::graph::DeformableRegistrationNode;

namespace
{
// Port type names are resolved through smgl's factory, so the graph's types
// have to be registered before anything can be serialized.
const bool kNodesRegistered = rt::graph::RegisterNodes();

// Smooth blob centered at (cx, cy)
auto MakeBlob(double cx, double cy) -> cv::Mat
{
    constexpr int SIZE = 128;
    constexpr double SIGMA = 20;
    cv::Mat img(SIZE, SIZE, CV_8UC1);
    for (int y = 0; y < SIZE; y++) {
        for (int x = 0; x < SIZE; x++) {
            const auto d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            img.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(
                255 * std::exp(-d2 / (2 * SIGMA * SIGMA)));
        }
    }
    return img;
}

class DeformableRegistrationNodeCache : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_TRUE(kNodesRegistered);
        cacheRoot_ = fs::temp_directory_path() /
                     ("rt_deformable_" + smgl::Uuid::Uuid4().string());
        fs::create_directories(cacheRoot_);
    }

    void TearDown() override { fs::remove_all(cacheRoot_); }

    fs::path cacheRoot_;
};
}  // namespace

TEST_F(DeformableRegistrationNodeCache, IntermediatesSurviveRoundTrip)
{
    Node node;
    node.fixedImage.post(MakeBlob(64, 64));
    node.movingImage.post(MakeBlob(68, 61));
    node.iterations.post(3);
    node.captureIntermediates.post(true);
    node.update();

    const auto expected = node.intermediates.val();
    ASSERT_GT(expected.size(), 1);

    const auto meta = node.serialize(true, cacheRoot_);
    Node restored;
    ASSERT_NO_THROW(restored.deserialize(meta, cacheRoot_));

    const auto result = restored.intermediates.val();
    ASSERT_EQ(result.size(), expected.size());

    // Compare by effect, as transforms are always loaded as composites
    rt::Transform::InputPointType pt;
    pt[0] = 50;
    pt[1] = 70;
    for (std::size_t i = 0; i < expected.size(); i++) {
        ASSERT_TRUE(result[i]);
        const auto e = expected[i]->TransformPoint(pt);
        const auto r = result[i]->TransformPoint(pt);
        EXPECT_NEAR(r[0], e[0], 1e-6) << "intermediate " << i;
        EXPECT_NEAR(r[1], e[1], 1e-6) << "intermediate " << i;
    }
}
