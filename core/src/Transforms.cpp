#include "rt/types/Transforms.hpp"

#include <itkCompositeTransformIOHelper.h>
#include <itkHDF5TransformIOFactory.h>
#include <itkMatlabTransformIOFactory.h>
#include <itkTransformFactory.h>
#include <itkTransformFileReader.h>
#include <itkTransformFileWriter.h>
#include <itkTxtTransformIOFactory.h>

using namespace rt;
namespace fs = std::filesystem;

namespace
{
// ITK only registers its IO factories automatically for targets which include
// ITK_USE_FILE. We link the ITK modules directly, so register them ourselves.
void RegisterTransformIO()
{
    [[maybe_unused]] static const bool registered = [] {
        itk::TxtTransformIOFactory::RegisterOneFactory();
        itk::HDF5TransformIOFactory::RegisterOneFactory();
        itk::MatlabTransformIOFactory::RegisterOneFactory();
        return true;
    }();
}
}  // namespace

void rt::WriteTransform(
    const fs::path& path, const Transform::Pointer& transform)
{
    RegisterTransformIO();

    // Always write a composite transform
    const auto t = CompositeTransform::New();
    t->AddTransform(transform);
    t->FlattenTransformQueue();

    const auto writer = itk::TransformFileWriter::New();
    writer->SetFileName(path.string());
    writer->SetInput(t);
    writer->Update();
}

auto rt::ReadTransform(const fs::path& path) -> Transform::Pointer
{
    // Register transforms and file formats
    RegisterTransformIO();
    itk::TransformFactoryBase::RegisterDefaultTransforms();

    // Read transform
    const auto reader = itk::TransformFileReader::New();
    reader->SetFileName(path.string());
    reader->Update();

    return dynamic_cast<CompositeTransform*>(
        reader->GetTransformList()->begin()->GetPointer());
}