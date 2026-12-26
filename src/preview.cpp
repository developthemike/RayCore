#include "preview.h"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <vector>

struct PreviewWindow::Impl {
    HWND hwnd = nullptr;
    bool open = false;
    int dragging = 0;  // 0: no drag, 1: orbit the camera, 2: move the light, 3: pan the camera
    WPARAM dragButton = 0;  // the button that started the drag: MK_LBUTTON, MK_MBUTTON or MK_RBUTTON
    int lastX = 0, lastY = 0;
    Input input;
    std::vector<uint8_t> frame;
    int frameW = 0, frameH = 0;

    void draw(HDC dc) const {
        if (frame.empty()) return;
        RECT rc;
        GetClientRect(hwnd, &rc);
        const int cw = rc.right - rc.left, ch = rc.bottom - rc.top;
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = frameW;
        bmi.bmiHeader.biHeight = -frameH;  // negative height = top-down rows
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        if (cw == frameW && ch == frameH) {  // the renderer scaled it already: plain copy
            SetDIBitsToDevice(dc, 0, 0, frameW, frameH, 0, 0, 0, frameH, frame.data(), &bmi,
                              DIB_RGB_COLORS);
            return;
        }
        // Only while the window is being resized, until a frame of the new size arrives.
        SetStretchBltMode(dc, COLORONCOLOR);
        StretchDIBits(dc, 0, 0, cw, ch, 0, 0, frameW, frameH, frame.data(), &bmi, DIB_RGB_COLORS,
                      SRCCOPY);
    }

    static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            const CREATESTRUCTA* cs = reinterpret_cast<const CREATESTRUCTA*>(lp);
            SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcA(hwnd, msg, wp, lp);
        }
        Impl* self = reinterpret_cast<Impl*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
        if (!self) return DefWindowProcA(hwnd, msg, wp, lp);

        switch (msg) {
            case WM_CLOSE:
                self->open = false;
                DestroyWindow(hwnd);
                return 0;
            case WM_DESTROY:
                self->open = false;
                self->hwnd = nullptr;
                return 0;
            case WM_ERASEBKGND:
                return 1;  // the image covers the whole client area
            case WM_SIZE:
                self->input.resized = true;
                return 0;
            case WM_PAINT: {
                PAINTSTRUCT ps;
                HDC dc = BeginPaint(hwnd, &ps);
                self->draw(dc);
                EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_LBUTTONDOWN:
            case WM_MBUTTONDOWN:
            case WM_RBUTTONDOWN:
                if (self->dragging) return 0;  // another button is already dragging
                self->dragging = msg == WM_MBUTTONDOWN ? 3 : msg == WM_RBUTTONDOWN || (wp & MK_SHIFT) ? 2 : 1;
                self->dragButton = msg == WM_LBUTTONDOWN   ? MK_LBUTTON
                                   : msg == WM_MBUTTONDOWN ? MK_MBUTTON
                                                           : MK_RBUTTON;
                self->lastX = (short)LOWORD(lp);
                self->lastY = (short)HIWORD(lp);
                SetCapture(hwnd);
                return 0;
            case WM_LBUTTONUP:
            case WM_MBUTTONUP:
            case WM_RBUTTONUP:
                // Ends the drag (WM_CAPTURECHANGED) once the button that started it is up. Another
                // button does not, such as the wheel pressed by accident while orbiting.
                if (self->dragging && !(wp & self->dragButton)) ReleaseCapture();
                return 0;
            case WM_CAPTURECHANGED:
                self->dragging = 0;
                return 0;
            case WM_MOUSEMOVE:
                if (self->dragging) {
                    const int x = (short)LOWORD(lp), y = (short)HIWORD(lp), d = self->dragging;
                    Input& in = self->input;
                    (d == 3 ? in.panX : d == 2 ? in.lightDragX : in.dragX) += (float)(x - self->lastX);
                    (d == 3 ? in.panY : d == 2 ? in.lightDragY : in.dragY) += (float)(y - self->lastY);
                    self->lastX = x;
                    self->lastY = y;
                }
                return 0;
            case WM_MOUSEWHEEL:
                self->input.wheel += (float)GET_WHEEL_DELTA_WPARAM(wp) / (float)WHEEL_DELTA;
                return 0;
            case WM_KEYDOWN:
                switch (wp) {
                    case VK_ESCAPE: self->input.quit = true; break;
                    case 'S': self->input.save = true; break;
                    case 'R': self->input.resetView = true; break;
                    case 'L': self->input.resetLight = true; break;
                    case VK_ADD:
                    case VK_OEM_PLUS: self->input.exposureSteps++; break;
                    case VK_SUBTRACT:
                    case VK_OEM_MINUS: self->input.exposureSteps--; break;
                    default: break;
                }
                return 0;
            default:
                break;
        }
        return DefWindowProcA(hwnd, msg, wp, lp);
    }
};

PreviewWindow::~PreviewWindow() {
    if (m_ && m_->hwnd) DestroyWindow(m_->hwnd);
    delete m_;
}

bool PreviewWindow::create(int width, int height, const char* title) {
    if (m_) return m_->open;
    m_ = new Impl;
    SetProcessDPIAware();  // show the image 1:1 instead of letting Windows rescale it

    HINSTANCE instance = GetModuleHandleA(nullptr);
    WNDCLASSEXA wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = &Impl::wndProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorA(nullptr, MAKEINTRESOURCEA(32512));  // IDC_ARROW
    wc.lpszClassName = "RayCorePreview";
    RegisterClassExA(&wc);

    // Client area = image size, shrunk if needed to fit on the screen.
    RECT work;
    SystemParametersInfoA(SPI_GETWORKAREA, 0, &work, 0);
    const double fit = std::min({1.0, 0.9 * (work.right - work.left) / width,
                                 0.9 * (work.bottom - work.top) / height});
    const DWORD style = WS_OVERLAPPEDWINDOW;
    RECT r{0, 0, (LONG)(width * fit), (LONG)(height * fit)};
    AdjustWindowRect(&r, style, FALSE);

    m_->hwnd = CreateWindowExA(0, wc.lpszClassName, title, style, CW_USEDEFAULT, CW_USEDEFAULT,
                               r.right - r.left, r.bottom - r.top, nullptr, nullptr, instance, m_);
    if (!m_->hwnd) return false;
    m_->open = true;
    ShowWindow(m_->hwnd, SW_SHOW);
    SetForegroundWindow(m_->hwnd);
    UpdateWindow(m_->hwnd);
    return true;
}

bool PreviewWindow::isOpen() const { return m_ && m_->open; }

void PreviewWindow::pump() {
    MSG msg;
    while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
}

void PreviewWindow::wait(int timeoutMs) {
    MsgWaitForMultipleObjects(0, nullptr, FALSE, (DWORD)timeoutMs, QS_ALLINPUT);
    pump();
}

void PreviewWindow::clientSize(int& width, int& height) const {
    width = height = 0;
    if (!isOpen()) return;
    RECT rc;
    GetClientRect(m_->hwnd, &rc);
    width = rc.right - rc.left;
    height = rc.bottom - rc.top;
}

void PreviewWindow::present(const uint8_t* bgra, int width, int height) {
    if (!isOpen()) return;
    m_->frame.assign(bgra, bgra + (size_t)width * height * 4);
    m_->frameW = width;
    m_->frameH = height;
    HDC dc = GetDC(m_->hwnd);
    m_->draw(dc);
    ReleaseDC(m_->hwnd, dc);
}

void PreviewWindow::setTitle(const char* title) {
    if (isOpen()) SetWindowTextA(m_->hwnd, title);
}

PreviewWindow::Input PreviewWindow::takeInput() {
    if (!m_) return Input{};
    const Input in = m_->input;
    m_->input = Input{};
    return in;
}

#elif !RAYCORE_HAVE_X11  // no preview window (preview_x11.cpp has the X11 one): render to file only

#include <cstdio>

struct PreviewWindow::Impl {};
PreviewWindow::~PreviewWindow() {}
bool PreviewWindow::create(int, int, const char*) {
    std::fprintf(stderr, "No preview window in this build (on Linux: install libx11-dev, then rebuild).\n");
    return false;
}
bool PreviewWindow::isOpen() const { return false; }
void PreviewWindow::pump() {}
void PreviewWindow::wait(int) {}
void PreviewWindow::clientSize(int& width, int& height) const { width = height = 0; }
void PreviewWindow::present(const uint8_t*, int, int) {}
void PreviewWindow::setTitle(const char*) {}
PreviewWindow::Input PreviewWindow::takeInput() { return Input{}; }

#endif
