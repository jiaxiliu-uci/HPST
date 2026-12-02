#include "GeometryObjects/CellGeo.h"
#include "Geometry/Geometry.h"
#include "GeometryObjects/PlaneGeo.h"
#include "GeometryObjects/CellUniqueId.h"
#include "art/Framework/Core/EDProducer.h"
#include "art/Framework/Core/ModuleMacros.h"
#include "art/Framework/Principal/Event.h"
#include "art/Framework/Principal/Handle.h"
#include "canvas/Persistency/Common/FindManyP.h"
#include "canvas/Persistency/Common/Ptr.h"
#include "fhiclcpp/ParameterSet.h"
#include "messagefacility/MessageLogger/MessageLogger.h"

#include "RecoBase/Cluster.h"
#include "RecoBase/Vertex.h"
#include "RecoBase/Prong.h"
#include "CVN/func/PixelMap.h"
#include "TVector3.h"
#include <dlfcn.h>
#include "Calibrator/Calibrator.h"
#include "RecoBase/RecoHit.h"
#include <torch/script.h>   
#include <ATen/Parallel.h>
#include <iostream>
#include <vector>
#include <memory>

namespace pst {

  struct Config {
    using Name = fhicl::Name;
    using Comment = fhicl::Comment;

    fhicl::Atom<std::string> InputSliceLabel{ Name("InputSliceLabel"), "slicer" };
    fhicl::Atom<std::string> InputPixelMap{ Name("InputPixelMap"), "cvnmap" };
    fhicl::Atom<std::string> VertexLabel{ Name("VertexLabel"), "elasticarmshs" };
    
    fhicl::Atom<std::string> InstanceName3D{ Name("InstanceName3D"), "PSTProng3D" };
    fhicl::Atom<std::string> InstanceName2D{ Name("InstanceName2D"), "PSTProng2D" };
    fhicl::Atom<bool> UseGeV{ Name("UseGeV"), true }; 
    fhicl::Atom<std::string> ModelPath{ Name("ModelPath"), "/exp/nova/app/users/jiaxiliu/root/" };
    fhicl::Atom<std::string> ModelName{ Name("ModelName"), "hpst_fixnew_last.torchscript" };

  };

  class PST : public art::EDProducer {
  public:
    using Parameters = art::EDProducer::Table<Config>;
    explicit PST(Parameters const& config);
    virtual ~PST();
    void produce(art::Event& evt) override;

  private:
    Config fConfig;
    const art::ProductToken<std::vector<rb::Cluster>> fSliceToken;
    std::string fPixelMapLabel;
    std::string fVertexLabel;
    std::string fInstanceName3D;
    std::string fInstanceName2D;
    bool fUseGeV;
    std::string fModelPath;    
    std::string fModelName;    
    torch::jit::script::Module fModule;
    const float kRoughPEToMeV = 15.1237;
    static const int kMaxInstances = 10;
    static const int kSemanticClasses = 6;
    
  };

  PST::PST(Parameters const& config)
    : EDProducer(config),
      fConfig(config()),
      fSliceToken(consumes<std::vector<rb::Cluster>>(config().InputSliceLabel())),
      fPixelMapLabel(config().InputPixelMap()),
      fVertexLabel(config().VertexLabel()),
      fInstanceName3D(config().InstanceName3D()),
      fInstanceName2D(config().InstanceName2D()),
      fUseGeV(config().UseGeV()),
      fModelPath(config().ModelPath()),
      fModelName(config().ModelName())
      {
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
        try {
          fModule = torch::jit::load(fModelPath + fModelName);
        }
        catch (const c10::Error& e) {
            throw art::Exception(art::errors::Configuration) 
                  << "Error loading the model from " << fModelPath;
        }
      produces<std::vector<rb::Prong>>(fInstanceName3D);
      produces<std::vector<rb::Prong>>(fInstanceName2D);
    }

  PST::~PST() {
      //if (fTorch) delete fTorch; 
  }

  void PST::produce(art::Event& evt)
  {
    auto png3D = std::make_unique<std::vector<rb::Prong>>();
    auto png2D = std::make_unique<std::vector<rb::Prong>>();  

    auto sliceHandle = evt.getHandle<std::vector<rb::Cluster>>(fSliceToken);
    if (!sliceHandle.isValid()) {
        mf::LogWarning("PST") << "Slice handle is invalid for label: " << fSliceToken;
        return;
    }
    if (sliceHandle->empty()) return;
    if (!sliceHandle.isValid() || sliceHandle->empty()) return;

    art::FindManyP<cvn::PixelMap> fmPixMap(sliceHandle, evt, fPixelMapLabel);
    art::InputTag vtxTag(fVertexLabel);
    auto assnHandle = evt.getHandle<art::Assns<rb::Vertex, rb::Cluster>>(vtxTag);

    art::FindManyP<rb::Vertex> fmVtx(sliceHandle, evt, vtxTag);

    for (size_t iSlice = 0; iSlice < sliceHandle->size(); ++iSlice) {
      auto const& vtxs = fmVtx.at(iSlice);
      if (vtxs.size() != 1) continue; 
      TVector3 vert = vtxs[0]->GetXYZ(); 

      auto const& pixMaps = fmPixMap.at(iSlice);
      if (pixMaps.empty()) continue;
      art::Ptr<cvn::PixelMap> pixelMapPtr = pixMaps[0];

      if (pixelMapPtr.isNonnull()) {
        const cvn::Boundary& bound = pixelMapPtr->Bound(); 

        art::Ptr<rb::Cluster> sliceptr(sliceHandle, iSlice);
      
        std::vector<art::Ptr<rb::CellHit>> sortedXHits;
        for (unsigned int i = 0; i < sliceptr->NXCell(); ++i) {
            sortedXHits.push_back(sliceptr->XCell(i));
        }
        std::sort(sortedXHits.begin(), sortedXHits.end(), [](const art::Ptr<rb::CellHit>& a, const art::Ptr<rb::CellHit>& b) {
            if (a->Plane() != b->Plane()) return a->Plane() < b->Plane();
            return a->Cell() < b->Cell();
        });

        std::vector<art::Ptr<rb::CellHit>> sortedYHits;
        for (unsigned int i = 0; i < sliceptr->NYCell(); ++i) {
            sortedYHits.push_back(sliceptr->YCell(i));
        }
        std::sort(sortedYHits.begin(), sortedYHits.end(), [](const art::Ptr<rb::CellHit>& a, const art::Ptr<rb::CellHit>& b) {
            if (a->Plane() != b->Plane()) return a->Plane() < b->Plane();
            return a->Cell() < b->Cell();
        });

        std::vector<std::vector<int>> viewX_pixels(2);
        std::vector<std::vector<int>> viewY_pixels(2);
        std::vector<float> viewX_energies;
        std::vector<float> viewY_energies;
        int base_plane = bound.FirstPlane();
        int first_cell_x = bound.FirstCell(0);
        int n_wire_x = bound.LastCell(0) - first_cell_x + 1;
        int first_cell_y = bound.FirstCell(1);
        int n_wire_y = bound.LastCell(1) - first_cell_y + 1;
        int n_plane = pixelMapPtr->NPlane()/2; 


          for (const auto& hit : sortedXHits) {
              int raw_plane = (int)hit->Plane();
              int p_col = (raw_plane - base_plane) / 2;
              int p_row = (int)hit->Cell() - (int)bound.FirstCell(0);
              std::cout<<"col&row:"<<p_col<<","<<p_row<<std::endl;
              if (p_col >= 0 && p_col < n_plane && p_row >= 0 && p_row < n_wire_x) {
              viewX_pixels[1].push_back(p_row);
              viewX_pixels[0].push_back(p_col);
              viewX_energies.push_back(hit->PE()/kRoughPEToMeV);
            }
          }

          for (const auto& hit : sortedYHits) {
              int raw_plane = (int)hit->Plane();
              int p_col = (raw_plane - base_plane) / 2;
              int p_row = (int)hit->Cell() - (int)bound.FirstCell(1);
              std::cout<<"col&row:"<<p_col<<","<<p_row<<std::endl;
              if (p_col >= 0 && p_col < n_plane && p_row >= 0 && p_row < n_wire_y){
              viewY_pixels[1].push_back(p_row);
              viewY_pixels[0].push_back(p_col);
              viewY_energies.push_back(hit->PE()/kRoughPEToMeV);
            }
          }
          int num_x = viewX_energies.size();
          std::vector<float> flat_coords_x;
          for(int j=0; j<num_x; ++j) {
              flat_coords_x.push_back((float)viewX_pixels[0][j]);
              flat_coords_x.push_back((float)viewX_pixels[1][j]);
          }
          int num_y = viewY_energies.size();
          std::vector<float> flat_coords_y;
          for(int j=0; j<num_y; ++j) {
              flat_coords_y.push_back((float)viewY_pixels[0][j]);
              flat_coords_y.push_back((float)viewY_pixels[1][j]);
          }

          std::vector<torch::jit::IValue> inputs;
          auto opts = torch::TensorOptions().dtype(torch::kFloat32);

          inputs.push_back(torch::from_blob(viewX_energies.data(), {num_x, 1}, opts).to(torch::kFloat32).clone().contiguous());
          inputs.push_back(torch::from_blob(flat_coords_x.data(),  {num_x, 2}, opts).to(torch::kFloat32).clone().contiguous());

          inputs.push_back(torch::from_blob(viewY_energies.data(), {num_y, 1}, opts).to(torch::kFloat32).clone().contiguous());
          inputs.push_back(torch::from_blob(flat_coords_y.data(),  {num_y, 2}, opts).to(torch::kFloat32).clone().contiguous());

          for (auto& ivalue : inputs) {
              ivalue = ivalue.toTensor().contiguous();
          }
          auto output_tuple = fModule.forward(inputs).toTuple();
          torch::Tensor pred_p[] = { output_tuple->elements()[0].toTensor(),  
                                     output_tuple->elements()[2].toTensor() }; 
          torch::Tensor pred_o[] = { output_tuple->elements()[1].toTensor(),  
                                     output_tuple->elements()[3].toTensor() }; 
          
          const std::vector<art::Ptr<rb::CellHit>>* hitLists[] = { &sortedXHits, &sortedYHits };

          art::ServiceHandle<geo::Geometry> geom;
          
          TVector3 vtx_pos(0, 0, 0);
          auto vtxHandle = evt.getHandle<std::vector<rb::Vertex>>(fConfig.InputSliceLabel()); 
          if (vtxHandle.isValid() && !vtxHandle->empty()) {
              const auto& vtx = (*vtxHandle)[0];
              vtx_pos.SetXYZ(vtx.GetX(), vtx.GetY(), vtx.GetZ());
          }

          struct InstanceGroup {
              std::vector<art::Ptr<rb::CellHit>> xHits;
              std::vector<art::Ptr<rb::CellHit>> yHits;
              std::vector<float> semanticSum;
              InstanceGroup() : semanticSum(kSemanticClasses, 0.0f) {}
          };
          std::vector<InstanceGroup> groups(kMaxInstances);

          for (int v = 0; v < 2; ++v) {
              auto obj_acc = pred_o[v].accessor<float, 2>(); 
              auto part_acc = pred_p[v].accessor<float, 2>();
              const auto& currentHits = *(hitLists[v]);
              std::string viewName = (v == 0 ? "X-View" : "Y-View");
              for (size_t i = 0; i < currentHits.size(); ++i) {
                  int bestInst = 0;
                  float maxObjProb = -1e9f;
                  for (int k = 0; k < kMaxInstances; ++k) {
                      if (obj_acc[i][k] > maxObjProb) { 
                          maxObjProb = obj_acc[i][k]; 
                          bestInst = k; 
                      }
                  }
                  if (v == 0) groups[bestInst].xHits.push_back(currentHits[i]);
                  else        groups[bestInst].yHits.push_back(currentHits[i]);
                  for (int s = 0; s < kSemanticClasses; ++s) 
                      groups[bestInst].semanticSum[s] += part_acc[i][s];
              }
          }

          for (int instID = 0; instID < kMaxInstances; ++instID) {
              auto& grp = groups[instID];
              if (grp.xHits.empty() && grp.yHits.empty()) continue;
              int finalSemantic = 0;
              float maxSemanticScore = -1.0f;
              for (int s = 0; s < 6; ++s) {
                  if (grp.semanticSum[s] > maxSemanticScore) {
                      maxSemanticScore = grp.semanticSum[s];
                      finalSemantic = s;
                  }
              }
              std::vector<art::Ptr<rb::CellHit>> allHits = grp.xHits;
              allHits.insert(allHits.end(), grp.yHits.begin(), grp.yHits.end());
              art::Ptr<rb::CellHit> startHit;
              double min_dist_sq = 1e18;
              TVector3 charge_center(0,0,0);
              double total_E = 0;
              for (const auto& hit : allHits) {
                  TVector3 hit_pos;
                  geom->Plane(hit->Plane())->Cell(hit->Cell())->GetCenter(hit_pos);
                  double d2 = (hit_pos - vtx_pos).Mag2();
                  if (d2 < min_dist_sq) {
                      min_dist_sq = d2;
                      startHit = hit;
                  }
                  double energy = hit->PE(); 
                  charge_center += hit_pos * energy;
                  total_E += energy;
              }
              if (total_E > 0) charge_center *= (1.0 / total_E);
              TVector3 final_start;
              geom->Plane(startHit->Plane())->Cell(startHit->Cell())->GetCenter(final_start);
              TVector3 final_dir = (charge_center - final_start).Unit();
              if (!grp.xHits.empty() && !grp.yHits.empty()) {
                  rb::Prong p3d;
                  for(auto const& h : allHits) p3d.Add(h);
                  p3d.SetStart(final_start);
                  p3d.SetDir(final_dir);
                  p3d.SetID(finalSemantic); 
                  png3D->push_back(std::move(p3d));
              } 
              else {
                  geo::View_t view = grp.xHits.empty() ? geo::kY : geo::kX;
                  double v0 = (view == geo::kX) ? final_start.X() : final_start.Y();
                  double z0 = final_start.Z();
                  double dv = (view == geo::kX) ? final_dir.X() : final_dir.Y();
                  double dz = final_dir.Z();
                  rb::Prong p2d(allHits, view, v0, z0, dv, dz, finalSemantic);
                  png2D->push_back(std::move(p2d));


              }
          }  
      }
    }
    evt.put(std::move(png3D), fConfig.InstanceName3D());
    evt.put(std::move(png2D), fConfig.InstanceName2D());
  }

} // namespace pst

DEFINE_ART_MODULE(pst::PST)
