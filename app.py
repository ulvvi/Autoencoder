import io
import os
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

st.set_page_config(page_title="Visualizador: Autoencoder Convolucional", layout="wide")

os.makedirs("imagens", exist_ok=True)
os.makedirs("pesos", exist_ok=True)

def compute_metrics(orig, recon):
    mse = float(np.mean((orig - recon) ** 2))
    frob = float(np.linalg.norm(orig - recon))
    psnr = float(10 * np.log10(1.0 / mse)) if mse > 1e-12 else float("inf")
    return mse, frob, psnr

def prepare_image(img, max_side=None, pad_factor=4):
    w, h = img.size
    if max_side is not None and max(w, h) > max_side:
        scale = max_side / max(w, h)
        new_w = max(pad_factor, int(round(w * scale)))
        new_h = max(pad_factor, int(round(h * scale)))
        img = img.resize((new_w, new_h))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    H, W, C = arr.shape

    pad_h = (pad_factor - H % pad_factor) % pad_factor
    pad_w = (pad_factor - W % pad_factor) % pad_factor
    if pad_h > 0 or pad_w > 0:
        arr_padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    else:
        arr_padded = arr

    return arr, arr_padded, (H, W)

def array_to_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()

def normalize_map(m):
    m_min, m_max = m.min(), m.max()
    if m_max - m_min < 1e-8:
        return np.zeros_like(m)
    return (m - m_min) / (m_max - m_min)

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d(48, 128, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, latent_channels, kernel_size=1, stride=1, padding=0),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 256, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, 128, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 48, kernel_size=1, stride=1, padding=0),
            nn.PixelShuffle(4),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)

st.sidebar.header("Configurações")

fonte_img = st.sidebar.radio("Origem da Imagem", ["Exemplo", "Fazer Upload"], index=0)

img_raw = None
img_id = ""

if fonte_img == "Exemplo":
    caminho_sapo = os.path.join("imagens", "sapo.png")
    if os.path.exists(caminho_sapo):
        img_raw = Image.open(caminho_sapo).convert("RGB")
        img_id = "sapo.png"
else:
    uploaded_file = st.sidebar.file_uploader("Escolha uma imagem", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        img_raw = Image.open(uploaded_file).convert("RGB")
        img_id = uploaded_file.name

st.sidebar.markdown("---")


res_opcao = st.sidebar.selectbox("Resolução", ["320px", "720px", "Original"], index=1)
mapa_res = {"320px": 320, "720px": 720, "Original": None}
max_side = mapa_res[res_opcao]

modo_execucao = st.sidebar.radio(
    "Modo de Operação",
    ["Carregar Pré-treinado", "Treinar"],
    index=0
)

pesos_disponiveis = [f for f in os.listdir("pesos") if f.endswith(".pt")]

if modo_execucao == "Carregar Pré-treinado":
    if len(pesos_disponiveis) > 0:
        peso_escolhido = st.sidebar.selectbox("Escolha o Preset pré-treinado", pesos_disponiveis)
    else:
        st.sidebar.warning("Nenhum preset encontrado na pasta 'pesos/'.")
        peso_escolhido = None
else:
    preset = st.sidebar.selectbox(
        "Perfil de Configuração",
        ["Equilibrado", "Alta Compressão", "Alta Fidelidade", "Manual"],
        index=0
    )
    if preset.startswith("Equilibrado"):
        default_k, default_epochs, default_lr = 4, 300, 0.005
    elif preset.startswith("Alta Compressão"):
        default_k, default_epochs, default_lr = 2, 300, 0.005
    elif preset.startswith("Alta Fidelidade"):
        default_k, default_epochs, default_lr = 16, 400, 0.003
    else:
        default_k, default_epochs, default_lr = 8, 300, 0.005

    k = st.sidebar.slider("Dimensões em z (k)", min_value=1, max_value=64, value=default_k, step=1)
    epochs = st.sidebar.slider("Épocas de treino", min_value=50, max_value=1000, value=default_epochs, step=50)
    lr = st.sidebar.select_slider("Passo (Learning Rate)", options=[0.001, 0.003, 0.005, 0.01], value=default_lr)

if img_raw is not None:
    img_arr, img_padded, (H, W) = prepare_image(img_raw, max_side=max_side, pad_factor=4)
    H_pad, W_pad, _ = img_padded.shape

    if modo_execucao == "Carregar Pré-treinado":
        if peso_escolhido and st.sidebar.button("Carregar"):
            caminho_pt = os.path.join("pesos", peso_escolhido)
            dados_salvos = torch.load(caminho_pt, map_location="cpu", weights_only=False)

            k_eff = dados_salvos["k_eff"]
            model = ConvAutoencoder(latent_channels=k_eff)
            model.load_state_dict(dados_salvos["state_dict"])
            model.eval()

            X_img = torch.from_numpy(img_padded).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                z_tensor = model.encode(X_img)
                recon_final = model.decode(z_tensor)
                img_ae = np.clip(recon_final.squeeze(0).permute(1, 2, 0).numpy(), 0.0, 1.0)[:H, :W, :]
                z_maps = z_tensor.squeeze(0).permute(1, 2, 0).numpy()
                z_np = z_maps.reshape(-1, k_eff)

            n_params = sum(p.numel() for p in model.parameters())
            mse_ae, frob_ae, psnr_ae = compute_metrics(img_arr, img_ae)

            st.session_state["ae_res"] = {
                "img_id": img_id,
                "model": model,
                "n_params": n_params,
                "z_tensor": z_tensor,
                "z_np": z_np,
                "z_maps": z_maps,
                "z_spatial_h": z_maps.shape[0],
                "z_spatial_w": z_maps.shape[1],
                "H": H,
                "W": W,
                "k_eff": k_eff,
                "img_arr": img_arr,
                "img_ae": img_ae,
                "mse_ae": mse_ae,
                "frob_ae": frob_ae,
                "psnr_ae": psnr_ae,
                "losses": dados_salvos.get("losses", [0.0]),
            }
            st.success(f"Preset '{peso_escolhido}' carregado")

    else:
        k_eff = k
        z_spatial_h = H_pad // 4
        z_spatial_w = W_pad // 4
        total_orig = H * W * 3
        total_z = z_spatial_h * z_spatial_w * k_eff

        st.info(
            f"Entrada ({res_opcao}): `{W}×{H}×3` ({total_orig:,} valores) "
            f"|| Gargalo: `{z_spatial_w}×{z_spatial_h}×{k_eff}` ({total_z:,} valores, {total_orig / total_z:.2f}x menor)"
        )

        if st.button("Treinar"):
            torch.manual_seed(42)
            losses = []
            progress = st.progress(0)

            passos_por_epoca = 5
            model = ConvAutoencoder(latent_channels=k_eff)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs * passos_por_epoca, eta_min=1e-4
            )
            l1_loss = nn.L1Loss()
            mse_loss = nn.MSELoss()

            X_img = torch.from_numpy(img_padded).permute(2, 0, 1).unsqueeze(0)

            for epoch in range(epochs):
                for _ in range(passos_por_epoca):
                    optimizer.zero_grad()
                    _, recon = model(X_img)
                    loss = l1_loss(recon, X_img) + mse_loss(recon, X_img)
                    loss.backward()
                    optimizer.step()
                    scheduler.step()

                losses.append(loss.item())
                if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
                    progress.progress((epoch + 1) / epochs)

            model.eval()
            with torch.no_grad():
                z_tensor = model.encode(X_img)
                recon_final = model.decode(z_tensor)
                img_ae = np.clip(recon_final.squeeze(0).permute(1, 2, 0).numpy(), 0.0, 1.0)[:H, :W, :]
                z_maps = z_tensor.squeeze(0).permute(1, 2, 0).numpy()
                z_np = z_maps.reshape(-1, k_eff)

            n_params = sum(p.numel() for p in model.parameters())
            mse_ae, frob_ae, psnr_ae = compute_metrics(img_arr, img_ae)

            st.session_state["ae_res"] = {
                "img_id": img_id,
                "model": model,
                "n_params": n_params,
                "z_tensor": z_tensor,
                "z_np": z_np,
                "z_maps": z_maps,
                "z_spatial_h": z_maps.shape[0],
                "z_spatial_w": z_maps.shape[1],
                "H": H,
                "W": W,
                "k_eff": k_eff,
                "img_arr": img_arr,
                "img_ae": img_ae,
                "mse_ae": mse_ae,
                "frob_ae": frob_ae,
                "psnr_ae": psnr_ae,
                "losses": losses,
            }

    res = st.session_state.get("ae_res")
    if res is not None and res["img_id"] == img_id:
        c_top1, c_top2 = st.columns([3, 1])
        with c_top1:
            st.caption(f"Modelo ativo: **k = {res['k_eff']}** | Resolução: **{res['W']}×{res['H']}** | Parâmetros: **{res['n_params']:,}**")
        with c_top2:
            nome_preset_salvar = f"sapo_k{res['k_eff']}_{res_opcao}.pt"
            if st.button(f"Salvar como '{nome_preset_salvar}'"):
                dados_para_salvar = {
                    "k_eff": res["k_eff"],
                    "state_dict": res["model"].state_dict(),
                    "losses": res["losses"],
                    "res_opcao": res_opcao,
                }
                caminho_salvar = os.path.join("pesos", nome_preset_salvar)
                torch.save(dados_para_salvar, caminho_salvar)
                st.toast(f"Preset salvo com sucesso em '{caminho_salvar}'!")

        tab1, tab2, tab3, tab4 = st.tabs([
            "1. Fluxo",
            "2. Espaço Latente (z)",
            "3. Testar só o Decoder",
            "4. Comparar",
        ])

        z_np = res["z_np"]
        z_maps = res["z_maps"]
        ordem_var = np.argsort(-z_np.var(axis=0))

        with tab1:
            c1, c2, c3 = st.columns([2, 1.3, 2])
            with c1:
                st.subheader("Entrada ($x$)")
                st.image(res["img_arr"], caption=f"Original ({res['W']}×{res['H']})", width="stretch")
                st.caption(f"Total: {res['H'] * res['W'] * 3:,} valores")

            with c2:
                st.subheader("Gargalo ($z = E(x)$)")
                mapa_principal = normalize_map(z_maps[:, :, ordem_var[0]])
                st.image(
                    mapa_principal,
                    caption=f"Canal #1 de z ({res['z_spatial_w']}×{res['z_spatial_h']}×{res['k_eff']})",
                    clamp=True,
                    width="stretch",
                )
                st.metric("Compressão de z", f"{(res['H']*res['W']*3) / z_np.size:.2f}x")
                st.caption(f"Total em z: {z_np.size:,} valores")

            with c3:
                st.subheader("Saída do Decoder ($\\hat{x} = D(z)$)")
                st.image(res["img_ae"], caption=f"Reconstruída ({res['W']}×{res['H']})", width="stretch")
                st.metric("MSE / PSNR", f"{res['mse_ae']:.6f} | {res['psnr_ae']:.2f} dB")
                st.caption(f"Norma de Frobenius do erro: {res['frob_ae']:.2f}")
                st.download_button(
                    "Baixar Reconstruída (PNG)",
                    data=array_to_png_bytes(res["img_ae"]),
                    file_name=f"decoder_k{res['k_eff']}.png",
                    mime="image/png",
                )

            st.subheader("Evolução durante o Treino")
            st.line_chart(res["losses"])

        with tab2:
            st.write(
                f"Cada um dos **{res['k_eff']} canais** de $z$ é um mapa comprimido "
                f"de tamanho **{res['z_spatial_w']}×{res['z_spatial_h']}** (ordenados da maior variância para a menor):"
            )
            num_mostrar = min(res["k_eff"], 16)
            cols = st.columns(4)
            for idx in range(num_mostrar):
                canal = ordem_var[idx]
                mapa = normalize_map(z_maps[:, :, canal])
                cols[idx % 4].image(
                    mapa,
                    caption=f"z[{canal}] (var={z_np[:, canal].var():.2f})",
                    clamp=True,
                    width="stretch",
                )
            if res["k_eff"] > 16:
                st.caption(f"Mostrando os 16 canais mais informativos de um total de {res['k_eff']}.")

        with tab3:
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                if res["k_eff"] > 1:
                    canais_ativos = st.slider("Canais de z ativos", 1, res["k_eff"], res["k_eff"])
                else:
                    canais_ativos = 1
                    st.info("k = 1")

            z_mod = res["z_tensor"].clone()
            if canais_ativos < res["k_eff"]:
                canais_zerar = ordem_var[canais_ativos:]
                z_mod[:, canais_zerar, :, :] = 0.0

            with torch.no_grad():
                recon_mod = res["model"].decode(z_mod)
                img_mod = np.clip(recon_mod.squeeze(0).permute(1, 2, 0).numpy(), 0.0, 1.0)[:res["H"], :res["W"], :]

            mse_mod, frob_mod, psnr_mod = compute_metrics(res["img_arr"], img_mod)

            dc1, dc2 = st.columns(2)
            with dc1:
                st.image(res["img_arr"], caption="Entrada Original (x)", width="stretch")
            with dc2:
                st.image(
                    img_mod,
                    caption=f"Decoder(z_mod) | {canais_ativos}/{res['k_eff']} canais | MSE: {mse_mod:.6f} | PSNR: {psnr_mod:.2f} dB",
                    width="stretch",
                )

        with tab4:
            modo = st.radio(
                "Modo de visualização",
                ["Original (x)", "Saída do Decoder", "Lupa"],
                horizontal=True,
            )
            if modo == "Original (x)":
                st.image(res["img_arr"], caption=f"Original ({res['W']}×{res['H']})", width="stretch")
            elif modo == "Saída do Decoder":
                st.image(
                    res["img_ae"],
                    caption=f"Saída do Decoder | MSE: {res['mse_ae']:.6f} | PSNR: {res['psnr_ae']:.2f} dB",
                    width="stretch",
                )
            else:
                rH, rW = res["H"], res["W"]
                max_crop = max(17, min(rH, rW))
                lc1, lc2, lc3 = st.columns(3)
                with lc1:
                    zx = st.slider("Posição horizontal (%)", 0, 100, 50)
                with lc2:
                    zy = st.slider("Posição vertical (%)", 0, 100, 30)
                with lc3:
                    crop_size = st.slider("Tamanho do recorte (px)", 16, max_crop, max(16, max_crop // 3))

                cw, ch = min(crop_size, rW), min(crop_size, rH)
                x0 = int((rW - cw) * (zx / 100.0))
                y0 = int((rH - ch) * (zy / 100.0))

                zc1, zc2 = st.columns(2)
                with zc1:
                    st.image(res["img_arr"][y0:y0+ch, x0:x0+cw], caption="Zoom: Entrada", width="stretch")
                with zc2:
                    st.image(res["img_ae"][y0:y0+ch, x0:x0+cw], caption="Zoom: Saída do Decoder", width="stretch")
else:
    pass