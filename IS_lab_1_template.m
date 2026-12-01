%Classification using perceptron
clear; clc;

%Reading apple images
A1=imread('apple_04.jpg');
A2=imread('apple_05.jpg');
A3=imread('apple_06.jpg');
A4=imread('apple_07.jpg');
A5=imread('apple_11.jpg');
A6=imread('apple_12.jpg');
A7=imread('apple_13.jpg');
A8=imread('apple_17.jpg');
A9=imread('apple_19.jpg');

%Reading pears images
P1=imread('pear_01.jpg');
P2=imread('pear_02.jpg');
P3=imread('pear_03.jpg');
P4=imread('pear_09.jpg');

%Calculate for each image, colour and roundness
%For Apples
hsv_value_A1=spalva_color(A1); metric_A1=apvalumas_roundness(A1);
hsv_value_A2=spalva_color(A2); metric_A2=apvalumas_roundness(A2);
hsv_value_A3=spalva_color(A3); metric_A3=apvalumas_roundness(A3);
hsv_value_A4=spalva_color(A4); metric_A4=apvalumas_roundness(A4);
hsv_value_A5=spalva_color(A5); metric_A5=apvalumas_roundness(A5);
hsv_value_A6=spalva_color(A6); metric_A6=apvalumas_roundness(A6);
hsv_value_A7=spalva_color(A7); metric_A7=apvalumas_roundness(A7);
hsv_value_A8=spalva_color(A8); metric_A8=apvalumas_roundness(A8);
hsv_value_A9=spalva_color(A9); metric_A9=apvalumas_roundness(A9);

%For Pears
hsv_value_P1=spalva_color(P1); metric_P1=apvalumas_roundness(P1);
hsv_value_P2=spalva_color(P2); metric_P2=apvalumas_roundness(P2);
hsv_value_P3=spalva_color(P3); metric_P3=apvalumas_roundness(P3);
hsv_value_P4=spalva_color(P4); metric_P4=apvalumas_roundness(P4);

%selecting features(color, roundness, 3 apples and 2 pears)
%A1,A2,A3,P1,P2
%building matrix 2x5
x1=[hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_P1 hsv_value_P2];
x2=[metric_A1 metric_A2 metric_A3 metric_P1 metric_P2];
% estimated features are stored in matrix P:
P=[x1;x2];

%Desired output vector
T=[1;1;1;-1;-1];

% generate random initial values of w1, w2 and b
w1 = randn(1);
w2 = randn(1);
b = randn(1);

% A1
v1 = x1(1)*w1 + x2(1)*w2 + b;
if v1 > 0
	y1 = 1;
else
	y1 = -1;
end
e1 = T(1) - y1;

% A2
v2 = x1(2)*w1 + x2(2)*w2 + b;
if v2 > 0
	y2 = 1;
else
	y2 = -1;
end
e2 = T(2) - y2;

% A3
v3 = x1(3)*w1 + x2(3)*w2 + b;
if v3 > 0
	y3 = 1;
else
	y3 = -1;
end
e3 = T(3) - y3;

% P1
v4 = x1(4)*w1 + x2(4)*w2 + b;
if v4 > 0
	y4 = 1;
else
	y4 = -1;
end
e4 = T(4) - y4;

% P2
v5 = x1(5)*w1 + x2(5)*w2 + b;
if v5 > 0
	y5 = 1;
else
	y5 = -1;
end
e5 = T(5) - y5;

% calculate the total error for these 5 inputs
e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);

% write training algorithm
eta = 0.1;      
iteration  = 0;
while e ~= 0
    iteration  = iteration  + 1;

    for n = 1:5
        v = x1(n)*w1 + x2(n)*w2 + b;
        if v > 0
            y = 1;
        else
            y = -1;
        end
        en = T(n) - y;
        w1 = w1 + eta*en*x1(n);
        w2 = w2 + eta*en*x2(n);
        b  = b  + eta*en;
    end

    v1 = x1(1)*w1 + x2(1)*w2 + b;
    v2 = x1(2)*w1 + x2(2)*w2 + b;
    v3 = x1(3)*w1 + x2(3)*w2 + b;
    v4 = x1(4)*w1 + x2(4)*w2 + b;
    v5 = x1(5)*w1 + x2(5)*w2 + b;

    if v1 > 0, y1 = 1; else, y1 = -1; end
    if v2 > 0, y2 = 1; else, y2 = -1; end
    if v3 > 0, y3 = 1; else, y3 = -1; end
    if v4 > 0, y4 = 1; else, y4 = -1; end
    if v5 > 0, y5 = 1; else, y5 = -1; end

    e1 = T(1) - y1;
    e2 = T(2) - y2;
    e3 = T(3) - y3;
    e4 = T(4) - y4;
    e5 = T(5) - y5;

	e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);
end

fprintf('Training finished after %d iteration\n', iteration );
fprintf('w1 = %.4f, w2 = %.4f, b = %.4f\n', w1, w2, b);

%% TESTING ON ALL FRUITS
x1_all = [hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_A4 hsv_value_A5 ...
    hsv_value_A6 hsv_value_A7 hsv_value_A8 hsv_value_A9 ...
    hsv_value_P1 hsv_value_P2 hsv_value_P3 hsv_value_P4];
x2_all = [metric_A1 metric_A2 metric_A3 metric_A4 metric_A5 ...
    metric_A6 metric_A7 metric_A8 metric_A9 ...
    metric_P1 metric_P2 metric_P3 metric_P4];

names = {'apple_04','apple_05','apple_06','apple_07','apple_11','apple_12', ...
    'apple_13','apple_17','apple_19','pear_01','pear_02','pear_03','pear_09'};

for i = 1:13
    v = x1_all(i)*w1 + x2_all(i)*w2 + b;
    if v > 0
        fprintf('%s -> apple\n', names{i});
    else
        fprintf('%s -> pear\n', names{i});
    end
end

%% ADDITIONAL TASK: Naive Bayes Classifier

apple_idx = (T' == 1);      
pear_idx  = (T' == -1);    

prior_apple = sum(apple_idx) / length(T);
prior_pear  = sum(pear_idx)  / length(T);

mu_x1_apple = mean(x1(apple_idx));  sd_x1_apple = std(x1(apple_idx));
mu_x2_apple = mean(x2(apple_idx));  sd_x2_apple = std(x2(apple_idx));
mu_x1_pear  = mean(x1(pear_idx));   sd_x1_pear  = std(x1(pear_idx));
mu_x2_pear  = mean(x2(pear_idx));   sd_x2_pear  = std(x2(pear_idx));

% Gaussian probability density function
gauss = @(x, mu, sd) exp(-(x - mu).^2 ./ (2*sd^2)) ./ (sd*sqrt(2*pi));

fprintf('\nNaive Bayes results:\n');
for n = 1:5
    score_apple = prior_apple * gauss(x1(n), mu_x1_apple, sd_x1_apple) ...
        * gauss(x2(n), mu_x2_apple, sd_x2_apple);
    score_pear  = prior_pear  * gauss(x1(n), mu_x1_pear,  sd_x1_pear) ...
        * gauss(x2(n), mu_x2_pear,  sd_x2_pear);
    if score_apple > score_pear
        y_nb = 1;
    else
        y_nb = -1;
    end
    fprintf('Example %d: y = %2d, desired = %2d\n', n, y_nb, T(n));
end

%% NAIVE BAYES TESTING ON ALL FRUITS
fprintf('\nNaive Bayes testing on all fruits:\n');
for i = 1:13
    score_apple = prior_apple * gauss(x1_all(i), mu_x1_apple, sd_x1_apple) ...
        * gauss(x2_all(i), mu_x2_apple, sd_x2_apple);
    score_pear  = prior_pear  * gauss(x1_all(i), mu_x1_pear,  sd_x1_pear) ...
        * gauss(x2_all(i), mu_x2_pear,  sd_x2_pear);
    if score_apple > score_pear
        fprintf('%s -> apple\n', names{i});
    else
        fprintf('%s -> pear\n', names{i});
    end
end
