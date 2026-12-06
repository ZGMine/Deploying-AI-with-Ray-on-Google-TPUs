# AGENTS.md — Large-Scale AI Training & Serving on Ray, PyTorch (TorchTPU), and Google Cloud TPUs

> **Team Playbook & Coding-Agent Specification**
> **Stack:** Ray (`Data`, `Train`, `Serve`, `KubeRay`) · PyTorch + TorchTPU (`tpu_dist`, DDP, FSDP2, `DTensor`) · Google Cloud Platform (GKE & Compute Engine) · Cloud TPU v6e (Trillium, 2-host multi-host slice) · Terraform · Podman / Distrobox
> **Supported Host OS:** Windows 10/11 (PowerShell + WSL2) · Ubuntu LTS · Fedora Workstation

---

## 1. Project Vision & Architectural Thesis

Modern frontier AI workloads are bottlenecked by memory bandwidth, interconnect throughput, and energy efficiency on general-purpose hardware. This project demonstrates the **new era of distributed AI infrastructure** built on two pillars:

1. **Purpose-Built Specialized Silicon (ASICs):**
   - **Google Cloud TPU v6e (Trillium)** — Custom AI ASICs built around systolic-array Matrix Multiply Units (MXUs), High Bandwidth Memory (32 GiB HBM / 1,638 GBps per chip), SparseCores, and an **800 GBps bidirectional Inter-Chip Interconnect (ICI)** designed specifically for large-scale matrix math and collective communication.
   - **Industry Trajectory (Hardwired AI Silicon):** Specialized accelerators represent the bridge toward extreme model-native silicon architectures such as **[Taalas](https://taalas.com/)** (*"The Model is The Computer"* — hardwiring AI models directly into custom silicon for orders-of-magnitude efficiency gains, showcased via **[ChatJimmy](https://chatjimmy.ai/)**).
2. **Unified Distributed AI Compute Plane ([Ray](https://docs.ray.io/en/latest/ray-overview/index.html)):**
   - Ray acts as the distributed operating system ("Kubernetes for AI workloads") across preprocessing (**Ray Data**), multi-host training (**Ray Train**), hyperparameter tuning (**Ray Tune**), and low-latency online inference (**Ray Serve** + **vLLM-TorchTPU**).
   - Paired with **[TorchTPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu)** (the open-source, PyTorch-native TPU backend co-developed by Google and Meta that supersedes deprecated PyTorch/XLA), teams write standard PyTorch (`torch.device("tpu")`, eager execution, `torch.compile(backend="tpu")`, `torch.distributed` with `tpu_dist`, DDP, FSDP2, `DeviceMesh`, and `DTensor`) and scale seamlessly across multi-host TPU slices.

### Target Topology for This Project (2-Host TPU v6e Slice)

Every team member provisions an identical **2-host multi-host TPU v6e slice** on their own GCP project:

| Parameter | Specification |
| --- | --- |
| **TPU Generation** | Cloud TPU v6e (Trillium) |
| **Machine Type** | `ct6e-standard-4t` (4 TPU v6e chips, 180 vCPUs, 720 GiB RAM, 400 Gbps NIC per host) |
| **Host Count (`numOfHosts`)** | **2 hosts** (2 VMs) |
| **Physical Topology** | `2x4` (8 TPU v6e chips total, 256 GiB aggregate HBM, interconnected via ICI) |
| **Ray Train Workers** | 8 logical workers (`1` TPU chip per worker process, `tpu_dist` backend) |
| **Recommended EU Zone** | `europe-west4-a` (Netherlands — lowest latency from Europe; US alternatives: `us-east5-a`, `us-east5-b`, `us-central1-b`, `us-east1-d`) |

> **Important 2026 Platform Notes (For Humans & Agents):**
> - **Use TorchTPU, NOT PyTorch/XLA:** PyTorch/XLA was deprecated and archived in November 2026. All new PyTorch code on Cloud TPU MUST use **`torch_tpu`** (`TorchTPU`) and the `tpu_dist` distributed backend. See [PyTorch on Cloud TPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu).
> - **Use GKE or Compute Engine, NOT legacy Cloud TPU API:** The legacy Cloud TPU API (`tpu.googleapis.com`) is in maintenance mode. Manage TPU v6e via **GKE + KubeRay Operator** (recommended primary path) or **Compute Engine Multi-Host TPU MIGs** (VM-only alternative). See [TPU Machines](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines#tpu_versions_and_workload_types).

---

## 2. Step 1 — Create Your Personal GCP Account & Claim Free Credits

Each team member works inside **their own isolated GCP project** so everyone receives **$300 USD in free trial credits** (valid for 90 days) plus 20+ Always Free products and the GKE Free Trial.

### Official Links
- **Google Cloud Free Program Overview:** [https://cloud.google.com/free](https://cloud.google.com/free)
- **Direct Free Trial Sign-Up ($300 Credit):** [https://console.cloud.google.com/freetrial](https://console.cloud.google.com/freetrial)
- **GCP Free Tier Documentation & Limits:** [https://cloud.google.com/free/docs/gcp-free-tier](https://cloud.google.com/free/docs/gcp-free-tier)
- **Cloud TPU Regions & Zones:** [https://docs.cloud.google.com/compute/docs/regions-zones/tpu-regions-zones](https://docs.cloud.google.com/compute/docs/regions-zones/tpu-regions-zones)
- **Cloud TPU Quotas:** [https://docs.cloud.google.com/tpu/docs/quota](https://docs.cloud.google.com/tpu/docs/quota)
- **GCP Pricing Calculator:** [https://cloud.google.com/products/calculator](https://cloud.google.com/products/calculator)

### Onboarding Checklist (Required for Every Team Member)

1. **Sign up** at [https://console.cloud.google.com/freetrial](https://console.cloud.google.com/freetrial) using a personal Google account and activate the **$300 free credit**. You are not auto-billed after the trial ends unless you manually upgrade.
2. **Create a dedicated project** in the [Google Cloud Console](https://console.cloud.google.com/):
   - Naming convention: `ray-tpu-mlops-<your-initials>` (example: `ray-tpu-mlops-jd`).
3. **Set a Billing Budget Alert immediately** at [Billing → Budgets & alerts](https://console.cloud.google.com/billing/budgets):
   - Set budget amount to `$100` (or `$250`) with email alerts at `25%`, `50%`, `80%`, and `100%`.
4. **Verify TPU v6e Quotas** at [IAM & Admin → Quotas](https://console.cloud.google.com/iam-admin/quotas):
   - Filter by `Dimensions: tpu_family:CT6E` (On-Demand) or `Name: Preemptible TPU slices v6e` (Spot) and `region:europe-west4` (or your chosen region).
   - Ensure you have quota for at least **8 TPU v6e chips** (`2x4` topology). If your limit is `0`, submit a [quota increase request](https://docs.cloud.google.com/docs/quotas/help/request_increase) early (free-trial accounts may need to upgrade billing or request Spot TPU quota).
   - Also verify **Persistent Disk SSD (GB)** quota is at least `500 GB` and **In-use IP addresses** is at least `8`.
5. **Credit Preservation Rule (CRITICAL):**
   - Always default to **Spot VMs** (`use_spot = true`) or **Flex-start** in Terraform for development and experiments (up to ~60–70% cost savings vs. on-demand).
   - **Always run `terraform destroy`** (or scale the TPU node pool to `0`) the moment your training or benchmark session finishes. Never leave idle TPU slices running overnight.

---

## 3. Step 2 — Cross-Platform Workstation Setup (Single Distrobox via `distrobox.ini`)

To guarantee every teammate has the **exact same toolchain and editor** (`gcloud`, `kubectl`, `gke-gcloud-auth-plugin`, `terraform`, `python3`, `ray`, and **VSCodium**) regardless of host OS—without needing `flake.nix` or custom base images—we use **one single Distrobox** declared in a root `distrobox.ini` manifest on top of a standard `ubuntu:24.04` image.

### Official Tooling Documentation
- **Distrobox Documentation:** [https://distrobox.it/](https://distrobox.it/)
- **Distrobox Assemble (`distrobox.ini`):** [https://distrobox.it/usage/distrobox-assemble/](https://distrobox.it/usage/distrobox-assemble/)
- **Podman Installation (Container Backend):** [https://podman.io/docs/installation](https://podman.io/docs/installation)
- **VSCodium Official Site:** [https://vscodium.com/](https://vscodium.com/)
- **Google Cloud CLI (`gcloud`) Install:** [https://docs.cloud.google.com/sdk/docs/install](https://docs.cloud.google.com/sdk/docs/install)
- **Terraform CLI Install:** [https://developer.hashicorp.com/terraform/install](https://developer.hashicorp.com/terraform/install)
- **Kubernetes `kubectl` Install:** [https://kubernetes.io/docs/tasks/tools/](https://kubernetes.io/docs/tasks/tools/)

### 3.1 Install Podman & Distrobox on Your Host OS

| Host OS | Prerequisites & Installation |
| --- | --- |
| **Ubuntu (22.04 / 24.04+)** | `sudo apt-get update && sudo apt-get install -y podman distrobox` *(for the latest Distrobox release, you can also use the [official install script](https://distrobox.it/#curl-or-wget))* |
| **Fedora (41 / 42+)** | `sudo dnf install -y podman distrobox` *(Podman is pre-installed on Fedora Silverblue/Atomic)* |
| **Windows 10/11** | Open PowerShell as Administrator and install WSL2 with Ubuntu (`wsl --install -d Ubuntu`), reboot if prompted, open the Ubuntu WSL2 terminal, and run the **Ubuntu** command above (`sudo apt-get update && sudo apt-get install -y podman distrobox`). WSLg automatically supports GUI apps like VSCodium. |

### 3.2 Standardized `distrobox.ini` Specification

All project CLI tools, Python dependencies, and VSCodium live inside a **single** Distrobox (`ray-tpu-dev`). When creating `distrobox.ini` at the repository root, use this exact manifest:

```ini
# distrobox.ini — Single team development environment (Ubuntu 24.04)
[ray-tpu-dev]
image=ubuntu:24.04
pull=true
# replace=false
start_now=false

# 1. Register official APT repositories (Google Cloud CLI, HashiCorp Terraform, VSCodium)
#    Google Cloud CLI is installed via official APT CLI packages (not the interactive tarball installer).
pre_init_hooks="export DEBIAN_FRONTEND=noninteractive CLOUDSDK_SKIP_PY_COMPILATION=1; apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg wget;"
pre_init_hooks="curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | gpg --batch --yes --dearmor -o /usr/share/keyrings/cloud.google.gpg && echo 'deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main' > /etc/apt/sources.list.d/google-cloud-sdk.list;"
pre_init_hooks="wget -qO- https://apt.releases.hashicorp.com/gpg | gpg --batch --yes --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg && echo 'deb [signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com noble main' > /etc/apt/sources.list.d/hashicorp.list;"
pre_init_hooks="wget -qO- https://gitlab.com/paulcarroty/vscodium-deb-rpm-repo/raw/master/pub.gpg | gpg --batch --yes --dearmor -o /usr/share/keyrings/vscodium-archive-keyring.gpg && printf 'Types: deb\nURIs: https://download.vscodium.com/debs\nSuites: vscodium\nComponents: main\nArchitectures: amd64 arm64\nSigned-by: /usr/share/keyrings/vscodium-archive-keyring.gpg\n' > /etc/apt/sources.list.d/vscodium.sources;"
pre_init_hooks="apt-get update;"

# 2. Core CLI, Python, Cloud, IaC, LaTeX (XeLaTeX + Beamer + BibLaTeX/Biber + minted/Pygments), and IDE packages
additional_packages="git unzip jq gettext-base openssh-client python3 python3-pip python3-venv python3-pygments"
additional_packages="google-cloud-cli google-cloud-cli-gke-gcloud-auth-plugin kubectl"
additional_packages="terraform"
additional_packages="texlive-xetex texlive-latex-recommended texlive-latex-extra texlive-pictures texlive-fonts-recommended texlive-bibtex-extra texlive-lang-french biber latexmk lmodern inkscape"
additional_packages="codium"

# 3. Install Ray CLI & pytest into a dedicated venv & forward host podman
# init_hooks="python3 -m venv /opt/ray-env && /opt/ray-env/bin/pip install --no-cache-dir --upgrade pip "ray[default]>=2.58.0" pytest;"
# init_hooks="ln -sf /opt/ray-env/bin/ray /usr/local/bin/ray && ln -sf /opt/ray-env/bin/pytest /usr/local/bin/pytest;"
# init_hooks="ln -sf /usr/bin/distrobox-host-exec /usr/local/bin/podman;"

# 4. Export VSCodium so it can also be launched from your host application menu
exported_apps="codium"
```

### 3.3 Assemble & Enter the Single Distrobox

From the repository root (on Ubuntu, Fedora, or Windows WSL2):

```bash
# Preview what distrobox assemble will create (optional)
distrobox assemble create --file distrobox.ini --dry-run

# Create and provision the single team Distrobox
distrobox assemble create --file distrobox.ini

# Enter the environment (automatically shares $HOME, SSH agent, and project workspace)
distrobox enter ray-tpu-dev

# Launch VSCodium from inside the Distrobox (or from your host application menu)
codium .
```

To rebuild from scratch after updating `distrobox.ini`:
```bash
distrobox assemble create --replace --file distrobox.ini
```

---

### 3.4 Authenticate & Initialize `gcloud` (Inside `ray-tpu-dev`)

Run these commands once inside `distrobox enter ray-tpu-dev`:

```bash
# 1. Interactive login & default project/region/zone setup
gcloud init

# 2. Generate Application Default Credentials (REQUIRED by Terraform Google Provider)
gcloud auth application-default login

# 3. Set standardized project variables
export PROJECT_ID="ray-tpu-mlops-<your-initials>"
export REGION="europe-west4"
export ZONE="europe-west4-a"

gcloud config set project "${PROJECT_ID}"
gcloud config set compute/region "${REGION}"
gcloud config set compute/zone "${ZONE}"

# 4. Verify the full Distrobox CLI stack
gcloud config list
terraform version
kubectl version --client
ray --version
codium --version
```

---

## 4. Step 3 — Infrastructure as Code with Terraform (2-Host TPU v6e)

To guarantee every team member gets **identical hardware, networking, IAM permissions, and Ray operator versions**, all GCP infrastructure is provisioned via Terraform under `infra/`.

### Official Links
- **Terraform Google Provider:** [https://registry.terraform.io/providers/hashicorp/google/latest/docs](https://registry.terraform.io/providers/hashicorp/google/latest/docs)
- **Terraform Support for GKE:** [https://docs.cloud.google.com/kubernetes-engine/docs/resources/use-terraform-gke](https://docs.cloud.google.com/kubernetes-engine/docs/resources/use-terraform-gke)
- **Provisioning TPUs in GKE (Terraform & gcloud):** [https://docs.cloud.google.com/kubernetes-engine/docs/how-to/tpus](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/tpus)
- **Enable Managed Ray Operator on GKE (Terraform):** [https://docs.cloud.google.com/kubernetes-engine/docs/add-on/ray-on-gke/how-to/enable-ray-on-gke](https://docs.cloud.google.com/kubernetes-engine/docs/add-on/ray-on-gke/how-to/enable-ray-on-gke)
- **KubeRay on TPU Trillium (Multi-Host Tutorial):** [https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/kuberay-trillium#multi-host_1](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/kuberay-trillium#multi-host_1)
- **Alternative — Compute Engine Multi-Host TPU MIGs:** [https://docs.cloud.google.com/compute/docs/tpus/create-tpu-mig-multi-host-slice](https://docs.cloud.google.com/compute/docs/tpus/create-tpu-mig-multi-host-slice)

### Primary Blueprint: GKE Standard + Managed KubeRay Operator + 2-Host TPU v6e Slice

Why GKE + KubeRay is our default architecture:
- Enabling `ray_operator_config` installs both the **managed KubeRay Operator** and the **GKE Ray TPU Mutating Webhook**.
- When Ray worker Pods are scheduled onto our 2-host TPU v6e slice (`2x4`), the webhook automatically injects `TPU_WORKER_ID`, `TPU_WORKER_HOSTNAMES`, `TPU_NAME`, `TORCH_TPU_TOPOLOGY`, and `TORCH_TPU_SLICEBUILDER_ADDRESSES`, and creates the required headless Service—eliminating error-prone manual networking.
- Enabling `ray_cluster_logging_config` and `ray_cluster_monitoring_config` automatically streams Ray logs and metrics to Google Cloud Observability.

#### Terraform Directory Layout (`infra/`)

```text
infra/
├── versions.tf              # Terraform & hashicorp/google provider pinning
├── variables.tf             # Parameterized project_id, region, zone, spot toggle
├── main.tf                  # APIs, GKE cluster, 2-host TPU v6e pool, GCS bucket, Artifact Registry
├── outputs.tf               # Cluster connect command, Artifact Registry URI, GCS bucket URI
└── terraform.tfvars.example # Template (copy to terraform.tfvars — NEVER commit real tfvars)
```

#### Reference Terraform Configuration

**`infra/versions.tf`**
```hcl
terraform {
  required_version = ">= 1.7.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}
```

**`infra/variables.tf`**
```hcl
variable "project_id" {
  description = "Personal GCP project ID for this team member."
  type        = string
}

variable "region" {
  description = "GCP region hosting Artifact Registry, GCS bucket, and TPU capacity."
  type        = string
  default     = "europe-west4"
}

variable "zone" {
  description = "GCP zone supporting TPU v6e (e.g., europe-west4-a, us-east5-a, us-central1-b)."
  type        = string
  default     = "europe-west4-a"
}

variable "cluster_name" {
  description = "GKE cluster name."
  type        = string
  default     = "ray-tpu-v6e-cluster"
}

variable "tpu_topology" {
  description = "TPU v6e topology: 2x4 = 2 hosts (8 chips total)."
  type        = string
  default     = "2x4"
}

variable "tpu_node_count" {
  description = "Number of TPU host VMs (must equal topology_chips / 4; 2x4 => 2 hosts)."
  type        = number
  default     = 2
}

variable "use_spot" {
  description = "Use Spot VMs for TPU nodes to conserve $300 free credits (cannot toggle in-place)."
  type        = bool
  default     = true
}

variable "enable_autoscaling_to_zero" {
  description = "Allow atomic scale-to-zero (0 <-> 2 hosts) when idle."
  type        = bool
  default     = false
}
```

**`infra/main.tf`**
```hcl
locals {
  required_apis = toset([
    "compute.googleapis.com",
    "container.googleapis.com",
    "artifactregistry.googleapis.com",
    "storage.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com",
  ])
}

data "google_project" "current" {
  project_id = var.project_id
}

# 1. Enable required Google Cloud APIs
resource "google_project_service" "apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# 2. Artifact Registry for our Ray + TorchTPU container images
resource "google_artifact_registry_repository" "ray_images" {
  location      = var.region
  repository_id = "ray-torchtpu"
  description   = "Container images for Ray + TorchTPU distributed training and serving"
  format        = "DOCKER"

  depends_on = [google_project_service.apis]
}

# 3. Shared GCS Bucket (MANDATORY for multi-host Ray Train checkpoints & datasets)
resource "google_storage_bucket" "ml_artifacts" {
  name                        = "${var.project_id}-ray-tpu-artifacts"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = true

  depends_on = [google_project_service.apis]
}

# 4. GKE Standard Cluster with Managed Ray Operator + Logging & Monitoring
resource "google_container_cluster" "ray_cluster" {
  name     = var.cluster_name
  location = var.zone

  # We manage explicit CPU head pool + TPU worker pool below
  remove_default_node_pool = true
  initial_node_count       = 1
  deletion_protection      = false

  release_channel {
    channel = "RAPID"
  }

  datapath_provider = "ADVANCED_DATAPATH" # GKE Dataplane V2

  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }

  addons_config {
    ray_operator_config {
      enabled = true
      ray_cluster_logging_config {
        enabled = true
      }
      ray_cluster_monitoring_config {
        enabled = true
      }
    }
  }

  depends_on = [google_project_service.apis]
}

# 5. CPU Node Pool (Ray Head Node + Ray Data CPU preprocessing workers)
resource "google_container_node_pool" "cpu_head_pool" {
  name       = "cpu-head-pool"
  cluster    = google_container_cluster.ray_cluster.id
  location   = var.zone
  node_count = 1

  node_config {
    machine_type = "n2-standard-8"
    disk_size_gb = 100
    disk_type    = "pd-ssd"
    oauth_scopes = ["https://www.googleapis.com/auth/cloud-platform"]

    gcfs_config {
      enabled = true # Image streaming for faster container startup
    }
  }
}

# 6. 2-Host TPU v6e (Trillium) Multi-Host Slice Node Pool (2x4 = 8 chips across 2 hosts)
resource "google_container_node_pool" "tpu_v6e_multihost_pool" {
  name               = "tpu-v6e-2x4-pool"
  cluster            = google_container_cluster.ray_cluster.id
  location           = var.zone
  node_locations     = [var.zone]
  initial_node_count = var.enable_autoscaling_to_zero ? 0 : var.tpu_node_count

  dynamic "autoscaling" {
    for_each = var.enable_autoscaling_to_zero ? [1] : []
    content {
      min_node_count  = 0
      max_node_count  = var.tpu_node_count
      location_policy = "ANY"
    }
  }

  node_config {
    machine_type = "ct6e-standard-4t"
    spot         = var.use_spot
    disk_size_gb = 100
    disk_type    = "pd-ssd"
    oauth_scopes = ["https://www.googleapis.com/auth/cloud-platform"]

    gcfs_config {
      enabled = true
    }
  }

  placement_policy {
    type         = "COMPACT"
    tpu_topology = var.tpu_topology
  }
}

# 7. Grant GKE default Kubernetes ServiceAccount access to GCS checkpoint bucket
resource "google_storage_bucket_iam_member" "gke_workload_gcs_access" {
  bucket = google_storage_bucket.ml_artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "principal://iam.googleapis.com/projects/${data.google_project.current.number}/locations/global/workloadIdentityPools/${var.project_id}.svc.id.goog/subject/ns/default/sa/default"

  depends_on = [google_container_cluster.ray_cluster]
}
```

**`infra/outputs.tf`**
```hcl
output "artifact_registry_uri" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.ray_images.repository_id}"
}

output "gcs_bucket_uri" {
  value = "gs://${google_storage_bucket.ml_artifacts.name}"
}

output "kubectl_connect_command" {
  value = "gcloud container clusters get-credentials ${google_container_cluster.ray_cluster.name} --zone ${var.zone} --project ${var.project_id}"
}
```

#### Provisioning & Teardown Commands

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your personal project_id, region, and zone

terraform init
terraform validate
terraform plan -out=tfplan
terraform apply tfplan

# Configure kubectl for your newly provisioned cluster
$(terraform output -raw kubectl_connect_command)

# ALWAYS tear down when done to preserve your $300 GCP credits!
terraform destroy
```

#### Alternative (Non-Kubernetes): Bare Compute Engine 2-Host TPU v6e MIG

If you want to benchmark **native PyTorch `torchrun`** or manual Ray VM clusters directly on Compute Engine VMs without GKE, follow [Create a MIG with multi-host TPU slices](https://docs.cloud.google.com/compute/docs/tpus/create-tpu-mig-multi-host-slice):
1. Create a `google_compute_instance_template` using `machine_type = "ct6e-standard-4t"`, `on_host_maintenance = "TERMINATE"`, `provisioning_model = "SPOT"`, and image project `ubuntu-os-accelerator-images`.
2. Create a `google_compute_resource_policy` with `workload_policy { type = "HIGH_THROUGHPUT", accelerator_topology = "2x4" }`.
3. Create a zonal `google_compute_instance_group_manager` with `target_size = 2`, `target_size_policy { mode = "BULK" }`, `default_action_on_failure = "DO_NOTHING"`, and attach the workload policy.

---

## 5. Step 4 — Building the Ray + PyTorch (TorchTPU) Runtime & Model

### Official Links
- **PyTorch on Cloud TPU (TorchTPU Overview):** [https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu)
- **TorchTPU GitHub & Docs:** [https://github.com/google-pytorch/torch_tpu](https://github.com/google-pytorch/torch_tpu) · [https://torchtpu.readthedocs.io/](https://torchtpu.readthedocs.io/)
- **PyTorch Additional Platforms:** [https://pytorch.org/get-started/additional-platforms/](https://pytorch.org/get-started/additional-platforms/)
- **Fine-Tune Models on Multi-Host TPUs with Ray & TorchTPU:** [https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/train-models-tpu-ray-torchtpu](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/train-models-tpu-ray-torchtpu)
- **Ray on GKE TPUs (KubeRay Guide):** [https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/tpu.html](https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/tpu.html)

### 5.1 Build & Push the Ray + TorchTPU Image (Using Podman or Docker)

Create `containers/ray-torchtpu.Containerfile`:

```dockerfile
# containers/ray-torchtpu.Containerfile
FROM us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest

# wget is required by KubeRay health probes; Ray >= 2.58.0 is required for TorchTrainer TPU support
RUN apt-get update && apt-get install -y --no-install-recommends wget \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir \
        "ray[default,data,train,serve]>=2.58.0" \
        "transformers>=5.5.0" \
        datasets \
        pyarrow \
        gcsfs
```

Build and push to your personal Artifact Registry using **Podman** (works identically on Linux and Windows):

```bash
export REGISTRY_URI="$(cd infra && terraform output -raw artifact_registry_uri)"
export IMAGE_URI="${REGISTRY_URI}/ray-torchtpu:latest"

# Authenticate Podman to Google Artifact Registry
gcloud auth print-access-token | podman login -u oauth2accesstoken --password-stdin "https://${REGION}-docker.pkg.dev"
gcloud auth print-access-token | podman login -u oauth2accesstoken --password-stdin "https://us-docker.pkg.dev"

# Build & push (explicit --platform linux/amd64 ensures x86_64 compatibility for TPU hosts)
podman build --platform linux/amd64 -t "${IMAGE_URI}" -f containers/ray-torchtpu.Containerfile .
podman push "${IMAGE_URI}"
```

### 5.2 Deploy the 2-Host TPU v6e `RayCluster` Manifest (`k8s/ray-cluster-v6e-2x4.yaml`)

Notice the 2-host settings: `numOfHosts: 2`, `google.com/tpu: "4"` per host (8 chips total), `cloud.google.com/gke-tpu-topology: 2x4`, and a `/dev/shm` memory mount for Ray's Plasma object store.

```yaml
# k8s/ray-cluster-v6e-2x4.yaml
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: ray-torchtpu-v6e
spec:
  headGroupSpec:
    rayStartParams:
      num-cpus: "4" # Enables CPU Ray Data preprocessing on the head node if needed
    template:
      spec:
        containers:
        - name: ray-head
          image: ${IMAGE_URI}
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-secret
                key: hf_api_token
                optional: true
          ports:
          - containerPort: 6379
            name: gcs
          - containerPort: 8265
            name: dashboard
          - containerPort: 10001
            name: client
          - containerPort: 8000
            name: serve
          resources:
            requests:
              cpu: "4"
              memory: "16Gi"
            limits:
              cpu: "4"
              memory: "16Gi"
  workerGroupSpecs:
  - groupName: v6e-2x4-workers
    replicas: 1
    minReplicas: 1
    maxReplicas: 1
    numOfHosts: 2 # Exactly 2 TPU v6e hosts (ct6e-standard-4t) = 8 TPU chips
    template:
      spec:
        containers:
        - name: ray-worker
          image: ${IMAGE_URI}
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-secret
                key: hf_api_token
                optional: true
          resources:
            requests:
              cpu: "64"
              memory: "200Gi"
              google.com/tpu: "4"
            limits:
              cpu: "64"
              memory: "200Gi"
              google.com/tpu: "4"
          volumeMounts:
          - mountPath: /dev/shm
            name: dshm
        volumes:
        - name: dshm
          emptyDir:
            medium: Memory
            sizeLimit: 100Gi
        nodeSelector:
          cloud.google.com/gke-tpu-accelerator: tpu-v6e-slice
          cloud.google.com/gke-tpu-topology: 2x4
```

Apply and verify that the KubeRay TPU webhook injected the multi-host coordination variables:

```bash
envsubst < k8s/ray-cluster-v6e-2x4.yaml | kubectl apply -f -
kubectl get pods -l ray.io/cluster=ray-torchtpu-v6e

# Verify webhook injection across the 2 TPU hosts
kubectl get pods -l ray.io/node-type=worker \
  -o=jsonpath='{range .items[0].spec.containers[0].env[*]}{.name}={.value}{"\n"}{end}' \
  | grep -E "TPU_WORKER_ID|TPU_WORKER_HOSTNAMES|TPU_NAME|TORCH_TPU_TOPOLOGY|TORCH_TPU_SLICEBUILDER_ADDRESSES"

# Forward Ray Dashboard (8265) and Ray Serve (8000) locally
kubectl port-forward svc/ray-torchtpu-v6e-head-svc 8265:8265 8000:8000 >/dev/null 2>&1 &
```

### 5.3 Smoke-Test Multi-Host ICI Collectives & `DTensor` Parity

Before launching full training, always verify that all **8 TPU cores across the 2 hosts** form a single `tpu_dist` process group over ICI using `ray.util.tpu.slice_placement_group(topology="2x4", accelerator_version="v6e", num_slices=1, resources_per_bundle={"TPU": 1})`:
- Each actor binds to `torch.device("tpu")`, calls `dist.init_process_group(backend="tpu_dist")`, runs a `dist.all_reduce` sum over ICI (expected sum for ranks `1..8` = `36.0`), and validates a `DeviceMesh("tpu", (8,))` `ColwiseParallel`/`RowwiseParallel` block against a CPU reference.
- Reference implementation: [GKE Ray Core TorchTPU Collectives Tutorial](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/train-models-tpu-ray-torchtpu#run-distributed-tensor-parallelism-with-ray-core).

---

## 6. Step 5 — 2-Host Distributed Pipeline on Ray (Pre-Processing, Training, Monitoring & Serving)

### Official Links
- **Ray for ML Infrastructure (Overview):** [https://docs.ray.io/en/latest/ray-air/getting-started.html](https://docs.ray.io/en/latest/ray-air/getting-started.html)
- **Ray Data (Streaming Preprocessing):** [https://docs.ray.io/en/latest/data/index.html](https://docs.ray.io/en/latest/data/index.html)
- **Ray Train + Ray Data Ingestion & Bottleneck Debugging:** [https://docs.ray.io/en/latest/train/user-guides/data-loading-preprocessing.html](https://docs.ray.io/en/latest/train/user-guides/data-loading-preprocessing.html)
- **Ray Train Overview & PyTorch Guide:** [https://docs.ray.io/en/latest/train/getting-started-pytorch.html](https://docs.ray.io/en/latest/train/getting-started-pytorch.html)
- **Ray Train Scale & Accelerators (TPUs):** [https://docs.ray.io/en/latest/train/user-guides/using-accelerators.html](https://docs.ray.io/en/latest/train/user-guides/using-accelerators.html)
- **Ray Observability & Dashboard:** [https://docs.ray.io/en/latest/ray-observability/index.html](https://docs.ray.io/en/latest/ray-observability/index.html) · [https://docs.ray.io/en/latest/ray-observability/getting-started.html](https://docs.ray.io/en/latest/ray-observability/getting-started.html)
- **Monitor TPU VMs & AI Telemetry Collector:** [https://docs.cloud.google.com/tpu/docs/monitor-tpu](https://docs.cloud.google.com/tpu/docs/monitor-tpu)
- **Ray Serve & Ray Serve LLM on Multi-Host TPUs:** [https://docs.ray.io/en/latest/serve/index.html](https://docs.ray.io/en/latest/serve/index.html) · [https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/serve-llm-tpu-ray-torchtpu](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/serve-llm-tpu-ray-torchtpu)

### 6.1 Distributed Data Preprocessing (`Ray Data`)

Never starve TPU MXUs waiting on CPU tokenization or image decoding. Use **Ray Data** for streaming, parallel preprocessing:

1. **Ingest:** Read directly from GCS Parquet/Arrow/JSON (`ray.data.read_parquet("gs://...")`) or Hugging Face datasets (`ray.data.from_huggingface(...)`).
2. **Preprocess on CPUs:** Run heavy transforms (tokenization, normalization, filtering) in `.map_batches(..., batch_size="auto")` **before** passing the dataset to `TorchTrainer`—never put heavy CPU transforms inside a PyTorch `collate_fn`.
3. **Reproducibility:** Set `DataContext.get_current().execution_options.preserve_order = True` and deterministic shuffle seeds when comparing runs.
4. **Streaming Split & Prefetch:** Pass `datasets={"train": train_ds, "val": val_ds}` to `TorchTrainer`. Inside `train_func`, each of the 8 TPU workers consumes its disjoint shard via:
   ```python
   shard = ray.train.get_dataset_shard("train")
   for batch in shard.iter_torch_batches(batch_size=per_device_batch_size, prefetch_batches=4):
       ...
   ```

### 6.2 Distributed Multi-Host Training (`Ray Train` + `TorchTPU` FSDP2 / DDP)

Configure `TorchTrainer` to gang-schedule **8 workers across our 2 TPU v6e hosts (`2x4`)** with `tpu_dist` collectives and GCS checkpointing:

```python
import os
import tempfile
import ray
import ray.train
from ray.train import Checkpoint, CheckpointConfig, RunConfig, ScalingConfig
from ray.train.torch import TorchConfig, TorchTrainer
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
import torch_tpu  # noqa: F401 — registers the native "tpu" device & "tpu_dist" backend

def train_func(config: dict) -> None:
    ctx = ray.train.get_context()
    world_rank = ctx.get_world_rank()
    world_size = ctx.get_world_size()  # 8 across 2 TPU v6e hosts
    device = ray.train.torch.get_device()

    # 1. Build or load PyTorch model in BF16 on TPU
    model = build_model(config).to(dtype=torch.bfloat16, device=device)

    # 2. Choose parallelism strategy:
    #    - Smaller models: model = ray.train.torch.prepare_model(model)  (DDP over tpu_dist)
    #    - Large models (LLMs / Transformers): PyTorch FSDP2 over ICI DeviceMesh
    mesh = init_device_mesh("tpu", (world_size,))
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)

    # Optional: full-graph compilation for peak MXU utilization
    # model = torch.compile(model, backend="tpu")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    train_shard = ray.train.get_dataset_shard("train")

    for epoch in range(config["num_epochs"]):
        model.train()
        total_loss = torch.zeros(1, device=device, dtype=torch.float32)
        steps = 0

        for batch in train_shard.iter_torch_batches(
            batch_size=config["batch_size_per_device"], prefetch_batches=4
        ):
            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            loss = model(input_ids=inputs, labels=labels).loss
            loss.backward()
            optimizer.step()

            total_loss += loss.detach().float()
            steps += 1

        torch.distributed.all_reduce(total_loss, op=torch.distributed.ReduceOp.AVG)
        metrics = {"epoch": epoch + 1, "loss": (total_loss / max(steps, 1)).item()}

        # 3. Distributed checkpoint upload to shared GCS bucket (required for multi-host)
        if world_rank == 0:
            with tempfile.TemporaryDirectory() as tmpdir:
                torch.save(model.state_dict(), os.path.join(tmpdir, "model.pt"))
                ray.train.report(metrics, checkpoint=Checkpoint.from_directory(tmpdir))
        else:
            ray.train.report(metrics)

# Launch across 2 hosts (8 TPU v6e chips)
trainer = TorchTrainer(
    train_loop_per_worker=train_func,
    train_loop_config={"lr": 2e-5, "num_epochs": 3, "batch_size_per_device": 4},
    datasets={"train": train_ds},
    torch_config=TorchConfig(backend="tpu_dist"),
    scaling_config=ScalingConfig(
        use_tpu=True,
        num_workers=8,               # 2 hosts * 4 chips/host = 8 workers
        topology="2x4",              # Matches GKE TPU v6e node pool
        accelerator_type="TPU-V6E",
        resources_per_worker={"TPU": 1},
    ),
    run_config=RunConfig(
        name="tpu-v6e-2host-run",
        storage_path=os.environ["GCS_STORAGE_PATH"],  # e.g., gs://<project>-ray-tpu-artifacts/runs
        checkpoint_config=CheckpointConfig(
            num_to_keep=2,
            checkpoint_score_attribute="loss",
            checkpoint_score_order="min",
        ),
    ),
)
result = trainer.fit()
```

Submit the job from your local devbox via the Ray Jobs CLI:

```bash
ray job submit \
  --address http://localhost:8265 \
  --working-dir . \
  --runtime-env-json '{"excludes": [".venv", ".git", "infra", "docs"]}' \
  -- python3 src/train/train_ray_tpu.py
```

### 6.3 Monitoring, Telemetry & Bottleneck Diagnosis

Every training run must be monitored across **four observability layers**:

| Layer | Tool / Endpoint | Key Signals to Watch |
| --- | --- | --- |
| **1. Ray Cluster & Job UI** | Ray Dashboard (`http://localhost:8265`) | Active workers across both hosts, `ray.io/tpu-slice-name` / `ray.io/tpu-worker-id` labels in **Cluster**, live driver/worker **Logs**, **Task Timeline** exported to [Perfetto UI](https://ui.perfetto.dev/). |
| **2. Data Ingest Bottlenecks** | Ray Train Grafana Dashboard (**Data Ingestion** row) | **Max Exposed Data Loading Time** (target: `0 ms`), **Percentage Data Loading Breakdown by Stage** (`Production Wait`, `Data Transfer`, `Collate`, `Finalize`), per-rank straggler detection. |
| **3. Hardware TPU Telemetry** | Google Cloud Monitoring ([AI Telemetry Collector](https://docs.cloud.google.com/tpu/docs/monitor-tpu)) | `instance/tpu/accelerator/duty_cycle` (target > 80%), `tensorcore_utilization`, `memory_bandwidth_utilization`, `memory_used` / `memory_total` (32 GiB HBM/chip), `ici_link_health`, `hbm_power_draw`. |
| **4. Operator & XLA Profiling** | `torch.profiler` + TensorBoard / **XProf** | Step time breakdown, XLA compilation cache hits (`torch.compile` warmup vs steady-state), collective communication overlap (`all_reduce` / `all_gather` over ICI). |

### 6.4 Production Serving on the 2-Host TPU v6e Slice (`Ray Serve` + `vLLM-TorchTPU`)

To complete the end-to-end training-to-serving lifecycle on the same Ray + TPU platform:
- Layer `ray[default,serve]` onto `vllm/vllm-torchtpu` (see [Serve LLMs on Multi-Host TPUs with Ray and TorchTPU](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/serve-llm-tpu-ray-torchtpu)).
- Configure `ray.serve.llm.LLMConfig` with:
  - `accelerator_type="TPU-V6E"`, `accelerator_config={"kind": "tpu", "topology": "2x4"}`, `placement_group_config={"bundle_per_worker": {"TPU": 1}}`
  - `engine_kwargs={"tensor_parallel_size": 8, "enable_prefix_caching": True}`
  - `runtime_env={"env_vars": {"TPU_MULTIHOST_BACKEND": "ray"}}`
- Expose an OpenAI-compatible `/v1/chat/completions` endpoint on port `8000` (via `serve run` or declaratively via a `RayService` CRD) and benchmark TTFT / TPOT / tokens-per-second with `vllm bench serve`.

---

## 7. Step 6 — Comparison: Ray Train + TorchTPU vs. Native PyTorch Distributed (`torchrun`)

A core deliverable of this project is an **architectural and empirical comparison** between Ray-orchestrated distributed training and native PyTorch Distributed (`torch.distributed` launched via `torchrun` or a Kubernetes Indexed `Job`) on the exact same 2-host TPU v6e slice.

### Official PyTorch Distributed References
- **PyTorch Distributed Overview:** [https://docs.pytorch.org/docs/stable/distributed.html](https://docs.pytorch.org/docs/stable/distributed.html)
- **PyTorch Elastic (`torchrun`):** [https://docs.pytorch.org/docs/stable/elastic/run.html](https://docs.pytorch.org/docs/stable/elastic/run.html)
- **PyTorch FSDP2 Tutorial:** [https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

### Architectural Comparison Matrix

| Dimension | Native PyTorch Distributed (`torchrun` / `torch.distributed`) | Ray Train (`TorchTrainer`) + `TorchTPU` |
| --- | --- | --- |
| **Underlying Collective Backend** | `torch.distributed` (`tpu_dist` over TPU ICI; `nccl` on GPUs) | **Identical** — `TorchTrainer` initializes the exact same `tpu_dist` process group underneath. |
| **Steady-State Step Throughput** | Baseline (100% native PyTorch/XLA execution) | **Virtually identical (~0–2% overhead)** during compute steps; often **faster end-to-end** when Ray Data eliminates CPU preprocessing stalls. |
| **Multi-Host TPU Slice Scheduling** | Manual: requires external orchestrator (SSH scripts, Slurm, or K8s `IndexedJob` + headless Service) to set `MASTER_ADDR`, `RANK`, `WORLD_SIZE`, `TORCH_TPU_SLICEBUILDER_ADDRESSES`. | Automated: `SlicePlacementGroup` + KubeRay TPU webhook gang-schedule intact physical TPU slices and inject topology metadata automatically. |
| **Heterogeneous Compute (CPU + TPU)** | Tightly coupled: data loading shares host CPUs with training processes via `DataLoader(num_workers=...)` + `DistributedSampler`. | Decoupled: **Ray Data** streams preprocessing across dedicated CPU nodes and prefetches directly into TPU worker memory. |
| **Fault Tolerance & Spot Preemption** | Manual/basic: `torchrun` supports elastic restarts on healthy nodes, but slice replacement & checkpoint resumption require custom wrapper scripts. | Built-in: `TorchTrainer` + `FailureConfig` + GCS `Checkpoint` automatically detect worker/slice failures, reschedule on a healthy slice, and resume from the latest checkpoint. |
| **Checkpointing & Storage** | Manual rank-0 coordination + manual GCS/S3 sync logic. | Declarative `RunConfig(storage_path="gs://...", checkpoint_config=...)` with automatic best-N retention. |
| **Observability** | Logs scattered per host unless wired into external stacks; relies on `torch.profiler` + W&B/TensorBoard. | Unified **Ray Dashboard** (cluster topology, aggregated logs, actor states, Perfetto timelines, Ray Data ingest metrics) + GKE Cloud Monitoring. |
| **Full MLOps Lifecycle** | Training only — requires separate systems for ETL (Spark), HPO (Optuna), and serving (vLLM/Triton). | Single unified Python runtime: **Ray Data → Ray Train → Ray Tune → Ray Serve**. |
| **Operational Footprint / Trade-off** | Minimal dependencies; ideal for single-purpose HPC/Slurm research scripts with fixed topology. | Adds Ray control plane (GCS, Head node, KubeRay operator); best for production ML platforms, Spot/cloud elasticity, and multi-stage pipelines. |

### Required Team Benchmark Protocol (`src/benchmarks/`)

To back our architectural claims with real measurements on our 2-host TPU v6e (`2x4`) slice, implement and run both training scripts on the **exact same model, dataset split, global batch size, precision (`bfloat16`), and seed**:

1. **Baseline (`src/benchmarks/native_torchrun_tpu.py`):** Native `torch.distributed` (`tpu_dist`) + PyTorch `DataLoader` + `DistributedSampler`, launched across the 2 hosts via `torchrun` (or K8s Indexed `Job`).
2. **Ray Pipeline (`src/train/train_ray_tpu.py`):** `Ray Data` + `Ray Train` (`TorchTrainer`) + `TorchTPU` (`tpu_dist`).
3. **Metrics to Record & Compare (for our slides & final report):**
   - Cold-start / setup time (provisioning + worker rendezvous)
   - Steady-state throughput (`tokens/sec` or `samples/sec`) and step latency (`ms/step`, p50/p99)
   - TPU Duty Cycle & TensorCore Utilization (%) from Cloud Monitoring
   - Exposed data loading time (`ms/batch`) under heavy preprocessing
   - Spot preemption / worker kill recovery time (kill 1 worker Pod mid-epoch and time recovery to active training)
   - Lines of infrastructure & boilerplate code required

---

## 8. Repository Structure & Guidelines for Coding Agents

When contributing code or automating tasks in this repository, both **AI coding agents** and **human developers** MUST follow this layout and these rules:

### Target Repository Layout

```text
.
├── AGENTS.md                        # This master team & agent guide
├── README.md                        # Concise project summary & quickstart
├── Sources.md                       # Curated reference links
├── distrobox.ini                    # Single Distrobox manifest (gcloud, terraform, kubectl, ray, vscodium)
├── requirements.txt                 # Local client/dev dependencies
├── containers/
│   ├── ray-torchtpu.Containerfile   # Ray + TorchTPU training image
│   └── serve-torchtpu.Containerfile # Ray Serve + vLLM-TorchTPU inference image
├── infra/
│   ├── versions.tf
│   ├── variables.tf
│   ├── main.tf                      # GKE + KubeRay + 2-host TPU v6e (2x4) + GCS + AR
│   ├── outputs.tf
│   └── terraform.tfvars.example
├── k8s/
│   ├── ray-cluster-v6e-2x4.yaml     # 2-host TPU v6e RayCluster CRD
│   ├── ray-service-v6e-2x4.yaml     # Declarative Ray Serve LLM deployment
│   └── native-torchrun-job.yaml     # K8s Indexed Job for native PyTorch benchmark
├── src/
│   ├── data/                        # Ray Data ingestion & preprocessing pipelines
│   ├── models/                      # PyTorch models (DDP / FSDP2 / DTensor)
│   ├── train/                       # Ray Train TorchTrainer entrypoints
│   ├── serve/                       # Ray Serve + vLLM-TorchTPU serving apps
│   └── benchmarks/                  # Native torchrun vs Ray Train comparison suite
├── tests/                           # Unit & CPU-mock tests (must run locally without TPUs)
└── docs/
    └── Slides/                      # LaTeX Beamer presentation
```

### Mandatory Engineering & Safety Rules for Agents

1. **Never Commit Secrets or Personal Identifiers:**
   - Ensure `.gitignore` excludes `infra/terraform.tfvars`, `infra/*.tfstate*`, `infra/tfplan`, `.env`, `*.json` service account keys, and Hugging Face tokens.
   - Always inject `HF_TOKEN` via Kubernetes `Secret` (`hf-secret`), never hardcoded in YAML or Python.
2. **Cross-Platform Compatibility:**
   - All scripts and documentation commands must work on **Ubuntu, Fedora, and Windows (PowerShell / WSL2)**—prefer Podman-compatible `Containerfile` syntax (avoid Docker-only buildx extensions unless explicitly noted) and use forward-slash container paths.
3. **TPU Compatibility & Local Testing:**
   - Never introduce deprecated `torch_xla` imports; always use native `torch` + `torch_tpu` (`torch.device("tpu")`, `backend="tpu_dist"`).
   - Provide a `--device cpu` / mock fallback flag in `src/` and unit tests in `tests/` so developers and CI can verify model shapes, data pipelines, and Ray Train wiring locally inside Podman/Distrobox before spending GCP TPU credits.
4. **Cost Guardrails:**
   - Always default Terraform to `use_spot = true` and `tpu_topology = "2x4"` (`tpu_node_count = 2`).
   - Never invoke `terraform apply` or create billable GCP resources autonomously without explicit human confirmation.
5. **Pre-Commit Verification Checklist:**
   - `terraform fmt -check -recursive infra/` and `terraform validate` (in `infra/`)
   - `kubectl apply --dry-run=client -f k8s/...` for Kubernetes manifests
   - `pytest tests/` for local Python unit tests

---

## 9. Complete Official Sources & Reference Index

All primary links from `Sources.md` plus standardized official documentation referenced across this guide:

| Category | Resource | Official URL |
| --- | --- | --- |
| **Specialized AI Silicon** | Taalas — Hardwired AI Silicon ("Hardcore Models") | [https://taalas.com/](https://taalas.com/) |
| **Specialized AI Silicon** | ChatJimmy — Live Specialized Silicon Inference Demo | [https://chatjimmy.ai/](https://chatjimmy.ai/) |
| **GCP Onboarding** | Google Cloud Free Program ($300 Credits & Free Tier) | [https://cloud.google.com/free](https://cloud.google.com/free) |
| **GCP Onboarding** | GCP Free Trial Sign-Up Console | [https://console.cloud.google.com/freetrial](https://console.cloud.google.com/freetrial) |
| **GCP CLI** | Install Google Cloud CLI (`gcloud`) — Linux, Windows, macOS | [https://docs.cloud.google.com/sdk/docs/install](https://docs.cloud.google.com/sdk/docs/install) |
| **Cross-OS Containers** | Podman Official Installation Guide | [https://podman.io/docs/installation](https://podman.io/docs/installation) |
| **Cross-OS Containers** | Distrobox Official Documentation | [https://distrobox.it/](https://distrobox.it/) |
| **Cross-OS Containers** | Distrobox Assemble (`distrobox.ini` Reference) | [https://distrobox.it/usage/distrobox-assemble/](https://distrobox.it/usage/distrobox-assemble/) |
| **IDE** | VSCodium Official Site & Linux Repo | [https://vscodium.com/](https://vscodium.com/) |
| **Infrastructure as Code** | Install Terraform CLI | [https://developer.hashicorp.com/terraform/install](https://developer.hashicorp.com/terraform/install) |
| **Infrastructure as Code** | Terraform Google Provider Documentation | [https://registry.terraform.io/providers/hashicorp/google/latest/docs](https://registry.terraform.io/providers/hashicorp/google/latest/docs) |
| **Cloud TPU Hardware** | Compute Engine TPU Machines, Versions & Workload Types | [https://docs.cloud.google.com/compute/docs/tpus/tpu-machines#tpu_versions_and_workload_types](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines#tpu_versions_and_workload_types) |
| **Cloud TPU Hardware** | Cloud TPU Regions & Zones Availability | [https://docs.cloud.google.com/compute/docs/regions-zones/tpu-regions-zones](https://docs.cloud.google.com/compute/docs/regions-zones/tpu-regions-zones) |
| **Cloud TPU Hardware** | Create a Compute Engine MIG with Multi-Host TPU Slices | [https://docs.cloud.google.com/compute/docs/tpus/create-tpu-mig-multi-host-slice](https://docs.cloud.google.com/compute/docs/tpus/create-tpu-mig-multi-host-slice) |
| **GKE + KubeRay + TPU** | Provisioning TPUs in GKE (gcloud & Terraform) | [https://docs.cloud.google.com/kubernetes-engine/docs/how-to/tpus](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/tpus) |
| **GKE + KubeRay + TPU** | Enable Ray Operator Add-on on GKE (gcloud & Terraform) | [https://docs.cloud.google.com/kubernetes-engine/docs/add-on/ray-on-gke/how-to/enable-ray-on-gke](https://docs.cloud.google.com/kubernetes-engine/docs/add-on/ray-on-gke/how-to/enable-ray-on-gke) |
| **GKE + KubeRay + TPU** | Configure KubeRay on TPU Trillium (Multi-Host) | [https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/kuberay-trillium#multi-host_1](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/kuberay-trillium#multi-host_1) |
| **GKE + KubeRay + TPU** | Fine-Tune Models on Multi-Host TPUs with Ray & TorchTPU | [https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/train-models-tpu-ray-torchtpu](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/train-models-tpu-ray-torchtpu) |
| **GKE + KubeRay + TPU** | Serve LLMs on Multi-Host TPUs with Ray & TorchTPU | [https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/serve-llm-tpu-ray-torchtpu](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/serve-llm-tpu-ray-torchtpu) |
| **PyTorch & TorchTPU** | PyTorch Additional Platforms Selector | [https://pytorch.org/get-started/additional-platforms/](https://pytorch.org/get-started/additional-platforms/) |
| **PyTorch & TorchTPU** | PyTorch on Cloud TPU (TorchTPU Stack) | [https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu) |
| **PyTorch & TorchTPU** | TorchTPU Repository & Documentation | [https://github.com/google-pytorch/torch_tpu](https://github.com/google-pytorch/torch_tpu) · [https://torchtpu.readthedocs.io/](https://torchtpu.readthedocs.io/) |
| **PyTorch Distributed** | PyTorch Distributed Communication (`torch.distributed`) | [https://docs.pytorch.org/docs/stable/distributed.html](https://docs.pytorch.org/docs/stable/distributed.html) |
| **PyTorch Distributed** | PyTorch FSDP2 Tutorial | [https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) |
| **Ray Framework** | Ray Official Overview | [https://docs.ray.io/en/latest/ray-overview/index.html](https://docs.ray.io/en/latest/ray-overview/index.html) |
| **Ray Framework** | Ray for ML Infrastructure (Unified AI Libraries) | [https://docs.ray.io/en/latest/ray-air/getting-started.html](https://docs.ray.io/en/latest/ray-air/getting-started.html) |
| **Ray Framework** | Ray Data — Scalable Streaming Preprocessing | [https://docs.ray.io/en/latest/data/index.html](https://docs.ray.io/en/latest/data/index.html) |
| **Ray Framework** | Ray Train — Distributed PyTorch Training | [https://docs.ray.io/en/latest/train/getting-started-pytorch.html](https://docs.ray.io/en/latest/train/getting-started-pytorch.html) |
| **Ray Framework** | Ray Train — Scale & TPU Accelerators (`ScalingConfig`) | [https://docs.ray.io/en/latest/train/user-guides/using-accelerators.html](https://docs.ray.io/en/latest/train/user-guides/using-accelerators.html) |
| **Ray Framework** | Ray Train — Data Loading & Bottleneck Debugging | [https://docs.ray.io/en/latest/train/user-guides/data-loading-preprocessing.html](https://docs.ray.io/en/latest/train/user-guides/data-loading-preprocessing.html) |
| **Ray Framework** | Ray Serve — Scalable Model Serving | [https://docs.ray.io/en/latest/serve/index.html](https://docs.ray.io/en/latest/serve/index.html) |
| **Ray Framework** | Use TPUs with KubeRay (`SlicePlacementGroup`) | [https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/tpu.html](https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/tpu.html) |
| **Observability** | Ray Monitoring, Debugging & Dashboard | [https://docs.ray.io/en/latest/ray-observability/index.html](https://docs.ray.io/en/latest/ray-observability/index.html) |
| **Observability** | Monitor TPU VMs & AI Telemetry Collector | [https://docs.cloud.google.com/tpu/docs/monitor-tpu](https://docs.cloud.google.com/tpu/docs/monitor-tpu) |
